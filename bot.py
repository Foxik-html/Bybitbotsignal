"""
Сторож сигналов тактики BTC M15 H1-only (Bybit linear BTCUSDT).
Только оповещает в Telegram. Решение о входе принимает человек. Это не финансовый совет.
Запуск раз в 15 минут (GitHub Actions). Секреты: TG_TOKEN, TG_CHAT_ID, (необязательно) DEPOSIT, MAX_LOT.
"""
import os, sys, time, math
import requests
import numpy as np
import pandas as pd

SYMBOL = "BTCUSDT"
HOSTS = ["https://api.bybit.com", "https://api.bytick.com"]
DEPOSIT = float(os.getenv("DEPOSIT") or 0)
MAX_LOT = float(os.getenv("MAX_LOT") or 0.003)
RISK = 0.02
MIN_STOP = 0.005
NEAR = 0.0015
FEE_MAKER, FEE_TAKER = 0.0002, 0.00055
MAX_AGE_MIN = 14


def fetch(interval, limit=200):
    last = None
    for host in HOSTS:
        try:
            r = requests.get(host + "/v5/market/kline", timeout=20,
                             params=dict(category="linear", symbol=SYMBOL, interval=interval, limit=limit))
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            js = r.json()
            if js.get("retCode") != 0:
                raise RuntimeError(js.get("retMsg"))
            rows = js["result"]["list"][::-1]
            df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "turn"])
            df["t"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
            for k in "ohlcv":
                df[k] = df[k].astype(float)
            return df[["t", "o", "h", "l", "c", "v"]].set_index("t")
        except Exception as e:
            last = f"{host}: {e}"
    raise RuntimeError("Bybit недоступен: " + str(last))


def psar(h, l, af0=0.02, step=0.02, afmax=0.2):
    n = len(h); sar = np.zeros(n); up = np.ones(n, bool)
    tu = True; sar[0] = l[0]; ep = h[0]; af = af0
    for i in range(1, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if tu:
            s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s: tu = False; s = ep; ep = l[i]; af = af0
            elif h[i] > ep: ep = h[i]; af = min(af + step, afmax)
        else:
            s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s: tu = True; s = ep; ep = h[i]; af = af0
            elif l[i] < ep: ep = l[i]; af = min(af + step, afmax)
        sar[i] = s; up[i] = tu
    return sar, up


def closed(df, minutes, now):
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def analyze(m15, h1, h4, now, max_age=MAX_AGE_MIN):
    m = closed(m15, 15, now)
    if len(m) < 40:
        return None
    age = (now - (m.index[-1] + pd.Timedelta(minutes=15))).total_seconds() / 60
    if age > max_age:
        return None
    s1, u1 = psar(h1.h.values, h1.l.values)
    trend_up = bool(u1[-1]); sar_h1 = s1[-1]
    h4_txt = "нет данных"
    if h4 is not None and len(h4) > 10:
        s4, u4 = psar(h4.h.values, h4.l.values)
        h4_up = bool(u4[-1])
        h4_txt = ("вверх" if h4_up else "вниз") + (", совпадает" if h4_up == trend_up else ", НЕ совпадает") + f" (SAR {s4[-1]:.0f})"
    o, h, l, c = (m[k].values for k in "ohlc")
    s15, _ = psar(h, l)
    i = len(m) - 1
    rng = h[i] - l[i]
    if rng <= 0:
        return None
    body = max(abs(c[i] - o[i]), 1e-9)
    sar_lvl = s15[i - 1]
    side = "long" if trend_up else "short"
    if side == "long":
        ext = l[i - 24:i].min()
        shadow = min(o[i], c[i]) - l[i]
        near_ext = l[i] <= ext * (1 + NEAR)
        near_sar = sar_lvl < c[i] and l[i] <= sar_lvl * (1 + NEAR)
        close_pos = (c[i] - l[i]) / rng
        close_ok = close_pos >= 2 / 3
        lvl_name = "SAR M15" if near_sar and not near_ext else "лой за 6 ч"
        stop_raw = l[i] * (1 - 0.0003)
    else:
        ext = h[i - 24:i].max()
        shadow = h[i] - max(o[i], c[i])
        near_ext = h[i] >= ext * (1 - NEAR)
        near_sar = sar_lvl > c[i] and h[i] >= sar_lvl * (1 - NEAR)
        close_pos = (h[i] - c[i]) / rng
        close_ok = close_pos >= 2 / 3
        lvl_name = "SAR M15" if near_sar and not near_ext else "хай за 6 ч"
        stop_raw = h[i] * (1 + 0.0003)
    ok = (near_ext or near_sar) and shadow >= 0.5 * rng and shadow >= 2 * body and close_ok
    if not ok:
        return None
    entry = c[i]
    stop = min(stop_raw, entry * (1 - MIN_STOP)) if side == "long" else max(stop_raw, entry * (1 + MIN_STOP))
    dist = abs(entry - stop)
    tp3 = entry + 3 * dist if side == "long" else entry - 3 * dist
    tp4 = entry + 4 * dist if side == "long" else entry - 4 * dist
    t_msk = (m.index[-1] + pd.Timedelta(minutes=15)).tz_convert("Europe/Moscow").strftime("%H:%M")
    lines = [
        f"{'ВХОД: ЛОНГ' if side == 'long' else 'ВХОД: ШОРТ'}  BTCUSDT  (свеча M15 закрылась в {t_msk} МСК)",
        f"H1: SAR {sar_h1:.0f}, тренд {'вверх' if trend_up else 'вниз'}. H4: {h4_txt}",
        f"Уровень: {lvl_name}",
        f"Свеча: тень {shadow / rng:.0%} диапазона, {shadow / body:.1f} тела, закрытие {close_pos:.0%} от края",
        f"Вход (лимитка): {entry:.1f}",
        f"Стоп: {stop:.1f}  ({dist:.0f} п., {dist / entry:.2%})",
        f"Тейк 4R: {tp4:.1f}   (3R: {tp3:.1f})",
    ]
    if DEPOSIT > 0:
        vol = math.floor(DEPOSIT * RISK / dist * 1000) / 1000
        cap = " (потолок)" if vol > MAX_LOT else ""
        vol = min(vol, MAX_LOT)
        if vol < 0.001:
            lines.append(f"Объём: минимальный лот 0.001 рискует {0.001 * dist / DEPOSIT:.1%} депозита. ПРОПУСК, если больше 5%.")
        else:
            loss = vol * dist + vol * entry * (FEE_MAKER + FEE_TAKER)
            lines.append(f"Объём: {vol:.3f} BTC{cap}. Убыток по стопу с комиссиями ~${loss:.2f} ({loss / DEPOSIT:.1%} депозита)")
    lines.append("Проверьте вручную: сильный уровень на пути к тейку, лимит 3 сделки/день, стоп на день после 2 минусов. Это не финансовый совет.")
    return "\n".join(lines)


def tg(text):
    token, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if not token or not chat:
        print(text); print("(TG_TOKEN/TG_CHAT_ID не заданы)"); return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data=dict(chat_id=chat, text=text), timeout=20)
    print("Telegram:", r.status_code, r.text[:200])


if __name__ == "__main__":
    if os.getenv("TEST") == "1":
        tg("Тест: бот-сторож H1-only запущен и пишет в Telegram.")
    try:
        m15 = fetch("15"); h1 = fetch("60"); h4 = fetch("240", 100)
    except Exception as e:
        print("ОШИБКА:", e)
        if os.getenv("TEST") == "1":
            tg("Тест: Bybit с этого сервера недоступен: " + str(e))
        sys.exit(1)
    now = pd.Timestamp.now(tz="UTC")
    print("Последняя цена:", m15.c.iloc[-1], "| сейчас UTC:", now)
    msg = analyze(m15, h1, h4, now)
    if msg:
        tg(msg)
    else:
        print("Сигнала нет")

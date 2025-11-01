import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# 🔹 1. So'nggi 60 kun sanalarini olish
dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(60, 0, -1)]

rates = []

# 🔹 2. Har bir sana uchun API dan USD kursini olish
for d in dates:
    url = f"https://cbu.uz/uz/arkhiv-kursov-valyut/json/USD/{d}/"
    try:
        response = requests.get(url).json()
        if response:  # Ba'zi kunlarda bo'sh bo'lishi mumkin
            rates.append({
                "Date": d,
                "Rate": float(response[0]['Rate'])
            })
    except Exception as e:
        print(f"{d} sanasi uchun ma'lumot topilmadi.")

# 🔹 3. DataFrame yaratish
df = pd.DataFrame(rates)
df = df.sort_values('Date').reset_index(drop=True)

print(df.head())
print(f"\nJami {len(df)} kunlik ma'lumot olindi.\n")

# 🔹 4. Ma'lumotni tayyorlash
values = df['Rate'].values.reshape(-1, 1)
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

# 5 ta kun asosida keyingi kunni o‘rganish
X, y = [], []
for i in range(5, len(scaled)):
    X.append(scaled[i-5:i])
    y.append(scaled[i])
X, y = np.array(X), np.array(y)

# 🔹 5. LSTM model
model = Sequential()
model.add(LSTM(64, activation='relu', input_shape=(5, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=300, verbose=0)

# 🔹 6. Bashorat (keyingi kun uchun)
x_input = scaled[-5:].reshape((1, 5, 1))
yhat = model.predict(x_input, verbose=0)
predicted_rate = scaler.inverse_transform(yhat)[0][0]

print(f"🔮 Ertangi kun (bashorat) USD kursi: {predicted_rate:.2f} so'm")

# 🔹 7. Grafik
plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Rate'], label='Haqiqiy kurs')
plt.axhline(predicted_rate, color='r', linestyle='--', label='Bashorat')
plt.xticks(rotation=45)
plt.title("USD kursi (so‘nggi 60 kun va LSTM bashorati)")
plt.legend()
plt.tight_layout()
plt.show()

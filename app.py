
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium

from streamlit_folium import st_folium
from math import radians, cos, sin, asin, sqrt


st.title("Soveltavan matematiikan ja fysiikan projekti")

st.write("Kävelyn analysointi phyfox-sovelluksen avulla mitatun kiihtyvyys- ja GPS-datan avulla")


# DATAN LUKEMINEN

df = pd.read_csv("https://raw.githubusercontent.com/topipie/SoveltavaMatFysProjekti/refs/heads/main/data/Linear%20Accelerometer.csv")
gps = pd.read_csv("https://raw.githubusercontent.com/topipie/SoveltavaMatFysProjekti/refs/heads/main/data/Location.csv")

t = df["Time (s)"]
s = df["Y (m/s^2)"]

plt.figure(figsize=(10, 4))
plt.plot(t, df["X (m/s^2)"], label="x")
plt.plot(t, df["Y (m/s^2)"], label="y")
plt.plot(t, df["Z (m/s^2)"], label="z")
plt.xlabel("Aika (s)")
plt.ylabel("Kiihtyvyys (m/s²)")
plt.title("Kiihtyvyyden komponentit")
plt.legend()
plt.grid()
st.pyplot(plt)
plt.close()


# FOURIER-ALIPÄÄSTÖSUODATUS

st.header("Kiihtyvyyden suodatus")

def alipaasto(signal, dt, cutoff):

    N = len(signal)
    freq = np.fft.fftfreq(N, dt)
    fourier = np.fft.fft(signal)

    fourier[np.abs(freq) > cutoff] = 0

    signal_cleaned = np.fft.ifft(fourier)

    return signal_cleaned.real


N = len(s)
dt = (np.max(t) - np.min(t)) / (N - 1)

cutoff = 1 / 0.4

acc_filt = alipaasto(s, dt, cutoff)

plt.figure(figsize=(10, 4))
plt.plot(t, s, label="Alkuperäinen", alpha=0.5)
plt.plot(t, acc_filt, label="Suodatettu")
plt.xlim(0, 10)
plt.xlabel("Aika (s)")
plt.ylabel("Kiihtyvyys (m/s²)")
plt.title("Alkuperäinen ja suodatettu kiihtyvyys")
plt.legend()
plt.grid()
st.pyplot(plt)
plt.close()


# ASKELMÄÄRÄN LASKEMINEN


st.header("Askelmäärän laskeminen")

acc_diff = np.diff(acc_filt)

huiput = np.sum(np.diff(np.sign(acc_diff)) != 0)

nollat_ylitykset = np.sum(
    np.diff(np.sign(acc_filt - np.mean(acc_filt))) != 0
)

askelmaara_huiput = round(huiput / 2)
askelmaara_nollat = round(nollat_ylitykset / 2)

st.write("Askelmäärä huippujen perusteella:", askelmaara_huiput)
st.write("Askelmäärä nollan ylitysten perusteella:", askelmaara_nollat)



# FOURIER-MUUNNOS JA TEHOSPEKTRI


st.header("Fourier-analyysi")

s = s - np.mean(s)

N = len(s)

fourier = np.fft.fft(s, N)

psd = fourier * np.conj(fourier) / N

freq = np.fft.fftfreq(N, dt)

L = np.arange(1, np.floor(N / 2), dtype="int")

plt.figure(figsize=(10, 4))
plt.plot(freq[L], psd[L].real)
plt.xlim(0, 10)
plt.xlabel("Taajuus (Hz)")
plt.ylabel("Teho")
plt.title("Kävelymittauksen tehospektri")
plt.grid()
st.pyplot(plt)
plt.close()



# FOURIER-ANALYYSIN TULOKSET


st.header("Fourier-analyysin tulokset")

f_max = freq[L][np.argmax(psd[L].real)]

mittausaika = np.max(t) - np.min(t)

T_askel = 1 / f_max

fourier_askelet = round(mittausaika * f_max)

st.write("Dominoiva taajuus:", round(f_max, 3), "Hz")
st.write("Jaksonaika:", round(T_askel, 3), "s")
st.write("Askelmäärä Fourier-analyysillä:", fourier_askelet)



# ASKELMÄÄRIEN VERTAILU


st.header("Askelmäärien vertailu")

vertailu = pd.DataFrame({
    "Menetelmä": [
        "Huiput",
        "Nollan ylitykset",
        "Fourier-analyysi"
    ],
    "Askelmäärä": [
        askelmaara_huiput,
        askelmaara_nollat,
        fourier_askelet
    ]
})

st.dataframe(vertailu, hide_index=True)



# GPS
# Poistetaan epätarkat havainnot.

gps = gps[gps["Horizontal Accuracy (m)"] < 6].reset_index(drop=True)

gps_t = gps["Time (s)"]



# KULJETUN MATKAN LASKEMINEN


def haversine(lon1, lat1, lon2, lat2):

    lon1, lat1, lon2, lat2 = map(
        radians, [lon1, lat1, lon2, lat2]
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2

    c = 2 * asin(sqrt(a))

    r = 6371000

    return c * r


gps["distance_calc"] = np.zeros(len(gps))

for i in range(len(gps) - 1):

    lon1 = gps["Longitude (°)"].iloc[i]
    lon2 = gps["Longitude (°)"].iloc[i + 1]

    lat1 = gps["Latitude (°)"].iloc[i]
    lat2 = gps["Latitude (°)"].iloc[i + 1]

    gps.loc[i + 1, "distance_calc"] = haversine(
        lon1, lat1, lon2, lat2
    )


gps["total_distance"] = gps["distance_calc"].cumsum()

kuljettu_matka = gps["total_distance"].iloc[-1]

mittausaika = gps_t.iloc[-1] - gps_t.iloc[0]

keskinopeus = kuljettu_matka / mittausaika



# ASKELPITUUS JA TULOKSET


st.header("Kävelyn tulokset")

askelpituus = kuljettu_matka / fourier_askelet

st.write("Askelmäärä:", fourier_askelet)
st.write("Kuljettu matka:", round(kuljettu_matka, 2), "m")
st.write("Keskinopeus:", round(keskinopeus, 2), "m/s")
st.write("Keskinopeus:", round(keskinopeus * 3.6, 2), "km/h")
st.write("Askelpituus:", round(askelpituus, 2), "m")



# KÄVELYREITTI KARTALLA


st.header("Kävelyreitti kartalla")

lat1 = gps["Latitude (°)"].mean()
lon1 = gps["Longitude (°)"].mean()

kartta = folium.Map(
    location=[lat1, lon1],
    zoom_start=15
)

folium.PolyLine(
    gps[["Latitude (°)", "Longitude (°)"]],
    color="blue",
    weight=3.5,
    opacity=1
).add_to(kartta)

st_folium(kartta, width=700, height=400)


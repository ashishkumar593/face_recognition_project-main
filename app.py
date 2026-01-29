import streamlit as st
import pandas as pd
import time
import os
from datetime import datetime
import subprocess
import sys

ts = time.time()
date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
timestamp = datetime.fromtimestamp(ts).strftime("%H:%M:%S")

from streamlit_autorefresh import st_autorefresh

count = st_autorefresh(interval=2000, limit=100, key="fizzbuzzcounter")

if count == 0:
    st.write("Count is zero")
elif count % 3 == 0 and count % 5 == 0:
    st.write("FizzBuzz")
elif count % 3 == 0:
    st.write("Fizz")
elif count % 5 == 0:
    st.write("Buzz")
else:
    st.write(f"Count: {count}")


ATTENDANCE_DIR = "Attendance"


def ensure_attendance_file():
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    attendance_path = os.path.join(ATTENDANCE_DIR, f"Attendance_{date}.csv")
    if not os.path.exists(attendance_path):
        empty_df = pd.DataFrame(columns=["NAME", "TIME"])
        empty_df.to_csv(attendance_path, index=False)
    return attendance_path


st.header("Attendance Viewer")

attendance_path = os.path.join(ATTENDANCE_DIR, f"Attendance_{date}.csv")

col1, col2 = st.columns(2)

with col1:
    if st.button("Create today's attendance file"):
        ensure_attendance_file()
        st.success(f"Created/ensured attendance file for {date}")

with col2:
    if st.button("Run recognizer (open webcam)"):
        # Launch recognizer in background using same python executable
        try:
            subprocess.Popen([sys.executable, "recognize_and_mark.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.success("Recognizer launched in background. Close the recognizer window to stop it.")
        except Exception as e:
            st.error(f"Failed to launch recognizer: {e}")


if os.path.exists(attendance_path):
    df = pd.read_csv(attendance_path)
    st.dataframe(df)
else:
    st.info(f"No attendance file found for {date}. Use the button above to create one or run the recognizer to generate entries.")
    empty_df = pd.DataFrame(columns=["NAME", "TIME"])
    st.dataframe(empty_df)
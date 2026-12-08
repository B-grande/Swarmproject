import subprocess
import time

open("positions.csv", "w").close()

# Run python3 data_collect.py
# In argos run the file to send data here
process = subprocess.Popen(["argos3", "-c", "experiments/triangle.argos"])

data = []
buf = ""

def parse(buf):
    *records, rest = buf.split(";")
    for rec in records:
        parts = rec.split(",")
        if len(parts) != 3:
            continue
        try:
            rid, x, y = int(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        data.append((rid, x, y))
        print(f"Robot {rid}: x={x:.3f}, y={y:.3f}")
    return rest

try:
    with open("positions.csv") as f:
        while process.poll() is None:
            chunk = f.read()
            if chunk:
                buf = parse(buf + chunk)
            else:
                time.sleep(0.05)
        buf = parse(buf + f.read())
except KeyboardInterrupt:
    process.terminate()
finally:
    if process.poll() is None:
        process.terminate()
    process.wait()
import subprocess
import time
import matplotlib.pyplot as plt
from collections import defaultdict as dict

open("positions.csv", "w").close()


def print_results():
    for rid,coords in data.items():
        plt.figure()
        x,y = zip(*coords)
        # Create the plot
        plt.plot(range(len(coords)),x, marker='o', linestyle='-', label =f"Robot {rid} x coordinate")
        plt.plot(range(len(coords)),y, marker='o', linestyle='-', label =f"Robot {rid} y coordinate")

        # Add labels and a title
        plt.title("Position data of Robot: ")
        plt.xlabel("X-Position")
        plt.ylabel("Y-Position")

        # Display the plot
        plt.show()

# Run python3 data_collect.py
# In argos run the file to send data here
process = subprocess.Popen(["argos3", "-c", "experiments/triangle.argos"])

data = dict(list)
buf = ""

def parse(buf):
    *records, rest = buf.split(";")
    for rec in records:
        parts = rec.split(",")
        if "show results" in rec:
            print_results()
        if len(parts) != 3:
            continue
        try:
            rid, x, y = int(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        # data.append((rid, x, y))
        # record_data(rid, x, y)
        data[rid].append((x, y))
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

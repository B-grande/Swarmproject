import subprocess
import pandas as pd

#launch argos
process = subprocess.Popen(
    ["argos3", "-c", "experiments/triangle.argos"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1
)

data = []

try:
    for line in process.stdout:
        line = line.strip()
        print(line, flush=True)
        if "POS," in line:

            values = line.split("POS,")[1].split(",")
            robot_id = int(values[1])
            x = float(values[2])
            y = float(values[3])

            data.append([robot_id, x, y])
            df = pd.DataFrame(
                data,
                columns=["id","x","y"]
            )
            print(df.tail(1))
except KeyboardInterrupt:
    print("Ending ARGoS Sim...")
    process.terminate()
finally:
    process.wait()
    df = pd.DataFrame(
        data,
        columns=["id", "x", "y"]
    )

    df.to_csv("sim_data.csv", index=False)
    print("Saved sim_data.csv")



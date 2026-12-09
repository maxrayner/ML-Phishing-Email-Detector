import csv


def loadModel():
    MODEL_FILENAME = "model.csv"
    weights = {}
    with open(MODEL_FILENAME,"r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            weights[row["name"]] = float(row["value"])
    
    return weights


def saveModel(weights):
    MODEL_FILENAME = "model.csv"
    with open(MODEL_FILENAME,"w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name","value"])
        for key, value in weights.items():
            writer.writerow([key,value])
    

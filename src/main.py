
# main logic of program
import data
import model
import network
import features

dataFeatures, results = data.getTrainingData()
dataFeatures = features.normaliseInputs(dataFeatures)
weights = model.loadModel()


weights = network.trainModel(dataFeatures, results, weights)
model.saveModel(weights)

for i in range(20):

    prediction, hidden = network.forwardPass(
        dataFeatures[i],
        weights
    )

    print(results[i], prediction)

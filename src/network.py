# Network part of project
import math


def sigmoid(x):
    return 1 / (1+math.exp(-x))

def ReLu(x):
    return max(0,x)

def forwardPass(email,weights):
    # hidden layer
    
    #first hidden neuron
    h1 = ReLu(
        email[0] * weights["i1_h1"] + 
        email[1] * weights["i2_h1"] + 
        email[2] * weights["i3_h1"] + 
        email[3] * weights["i4_h1"] + 
        email[4] * weights["i5_h1"] + 
        email[5] * weights["i6_h1"] + 
        email[6] * weights["i7_h1"] + 
        weights["hb1"]
    )

    #second hidden neuron
    h2 = ReLu(
        email[0] * weights["i1_h2"] + 
        email[1] * weights["i2_h2"] + 
        email[2] * weights["i3_h2"] + 
        email[3] * weights["i4_h2"] + 
        email[4] * weights["i5_h2"] + 
        email[5] * weights["i6_h2"] + 
        email[6] * weights["i7_h2"] + 
        weights["hb2"]
    )

    #third hidden neuron
    h3 = ReLu(
        email[0] * weights["i1_h3"] + 
        email[1] * weights["i2_h3"] + 
        email[2] * weights["i3_h3"] + 
        email[3] * weights["i4_h3"] + 
        email[4] * weights["i5_h3"] + 
        email[5] * weights["i6_h3"] + 
        email[6] * weights["i7_h3"] + 
        weights["hb3"]
    )

    #fourth hidden neuron
    h4 = ReLu(
        email[0] * weights["i1_h4"] + 
        email[1] * weights["i2_h4"] + 
        email[2] * weights["i3_h4"] + 
        email[3] * weights["i4_h4"] + 
        email[4] * weights["i5_h4"] + 
        email[5] * weights["i6_h4"] + 
        email[6] * weights["i7_h4"] + 
        weights["hb4"]
    )

    #fifth hidden neuron
    h5 = ReLu(
        email[0] * weights["i1_h5"] + 
        email[1] * weights["i2_h5"] + 
        email[2] * weights["i3_h5"] + 
        email[3] * weights["i4_h5"] + 
        email[4] * weights["i5_h5"] + 
        email[5] * weights["i6_h5"] + 
        email[6] * weights["i7_h5"] + 
        weights["hb5"]
    )

    #sixth hidden neuron
    h6 = ReLu(
        email[0] * weights["i1_h6"] + 
        email[1] * weights["i2_h6"] + 
        email[2] * weights["i3_h6"] + 
        email[3] * weights["i4_h6"] + 
        email[4] * weights["i5_h6"] + 
        email[5] * weights["i6_h6"] + 
        email[6] * weights["i7_h6"] + 
        weights["hb6"]
    )

    #output 
    prediction = sigmoid(
        h1 * weights["h1_o1"] + 
        h2 * weights["h2_o1"] +
        h3 * weights["h3_o1"] +
        h4 * weights["h4_o1"] +
        h5 * weights["h5_o1"] +
        h6 * weights["h6_o1"] +
        weights["ob"]
    )

    return prediction,[h1,h2,h3,h4,h5,h6]

def trainModel(features,results,weights):
    learningRate = 0.1

    for epoch in range(100):
        for i in range(len(features)):

            prediction, hidden = forwardPass(
                features[i],
                weights
            )

            actual = results[i]

            error = actual - prediction

            weights["h1_o1"] += learningRate * error * hidden[0]
            weights["h2_o1"] += learningRate * error * hidden[1]
            weights["h3_o1"] += learningRate * error * hidden[2]
            weights["h4_o1"] += learningRate * error * hidden[3]
            weights["h5_o1"] += learningRate * error * hidden[4]
            weights["h6_o1"] += learningRate * error * hidden[5]
            weights["ob"] += learningRate * error   
    
    return weights




def normaliseInputs(email):
    newEmail = []
    for record in email:
        newEmail.append([        
            record[0] / 10, # urgent 
            record[1] / 5, # creds
            record[2] / 10, # links
            record[3] / 5, # threat language
            record[4] / 10, # exclamation marks
            record[5] / 20, # capital words
            record[6] / 200 # word count
        ])
    return newEmail

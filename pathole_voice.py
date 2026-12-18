import pyttsx3

engine = pyttsx3.init()

engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

decision = "MOVE LEFT"

if decision == "MOVE LEFT":
    message = "Pothole ahead. Move left."

elif decision == "MOVE RIGHT":
    message = "Pothole ahead. Move right."

elif decision == "STOP - BOTH SIDES BLOCKED":
    message = "Pothole ahead. Stop. Both sides are blocked."

else:
    message = "Path is clear."

print("Voice:", message)

engine.say(message)
engine.runAndWait()
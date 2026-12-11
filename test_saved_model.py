import joblib

# Load saved model
model = joblib.load("ticket_priority_model.joblib")

# Sample support tickets
new_tickets = [
    "Production website is down and all users cannot access it",
    "Please change the button colour to blue",
]

# Predict ticket priorities
predictions = model.predict(new_tickets)

print("SAVED MODEL PREDICTIONS:")

for ticket, priority in zip(new_tickets, predictions):
    print(f"Ticket: {ticket}")
    print(f"Predicted Priority: {priority}")
    print()

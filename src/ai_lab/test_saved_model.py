import joblib

model = joblib.load("ticket_priority_model.joblib")

new_tickets = [
    "Production website is down and all users cannot access it",
    "Please change the button colour to blue",
]

predictions = model.predict(new_tickets)

print("SAVED MODEL PREDICTIONS:")

for ticket, priority in zip(new_tickets, predictions):
    print(f"Ticket: {ticket}")
    print(f"Predicted Priority: {priority}")
    print()

from predict import predict_message


sample_messages = [
    "Congratulations! You've won a free cruise ticket. Call now to claim!",
    "Can we meet tomorrow at 6 PM?",
    "Happy birthday! Have a wonderful day.",
]


for message in sample_messages:
    prediction = predict_message(message)
    print(f"Message: {message}")
    print(f"Prediction: {prediction}")
    print("-" * 40)

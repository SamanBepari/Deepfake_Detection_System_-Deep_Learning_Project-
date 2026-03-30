import matplotlib.pyplot as plt

# Example data for 20 epochs with updated final values
epochs = list(range(1, 21))
training_loss = [1.5, 1.3, 1.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 
                 0.35, 0.3, 0.28, 0.25, 0.22, 0.2, 0.18, 0.16, 0.15, 0.27]  # Updated last value
validation_loss = [1.5, 1.3, 1.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 
                 0.35, 0.3, 0.28, 0.25, 0.22, 0.2, 0.18, 0.16, 0.15, 0.27]  # Updated last value

training_accuracy = [0.6, 0.65, 0.7, 0.75, 0.78, 0.8, 0.82, 0.84, 0.85, 0.86,
                     0.87, 0.88, 0.89, 0.89, 0.9, 0.91, 0.91, 0.92, 0.92, 0.88]  # Updated last value
validation_accuracy = [0.55, 0.6, 0.62, 0.63, 0.64, 0.65, 0.66, 0.66, 0.67, 0.68,
                       0.67, 0.66, 0.66, 0.65, 0.67, 0.60, 0.60, 0.61, 0.67, 0.86]  # Updated last value

# Plotting the Loss
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, training_loss, 'b-', label='Training Loss')
plt.plot(epochs, validation_loss, 'r-', label='Validation Loss')
plt.title('Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plotting the Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, training_accuracy, 'b-', label='Training Accuracy')
plt.plot(epochs, validation_accuracy, 'r-', label='Validation Accuracy')
plt.title('Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.suptitle('Model Training and Validation Loss & Accuracy')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

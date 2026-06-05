
document.addEventListener('DOMContentLoaded', () => {
    const predictionForm = document.getElementById('predictionForm');
    const predictionResult = document.getElementById('predictionResult');

    predictionForm.addEventListener('submit', async (event) => {
        event.preventDefault();

        const features = [
            parseFloat(document.getElementById('pregnancies').value),
            parseFloat(document.getElementById('glucose').value),
            parseFloat(document.getElementById('bloodPressure').value),
            parseFloat(document.getElementById('skinThickness').value),
            parseFloat(document.getElementById('insulin').value),
            parseFloat(document.getElementById('bmi').value),
            parseFloat(document.getElementById('dpf').value),
            parseFloat(document.getElementById('age').value)
        ];

        try {
            // In a Colab environment, you might need to use an ngrok URL or similar for the backend
            // For local development, it would typically be 'http://127.0.0.1:5000/predict'
            // For this setup, we'll assume the backend is accessible at /predict relative to the current host
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ features: features }),
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            predictionResult.textContent = `Prediction: ${data.prediction}`;
            predictionResult.className = `result ${data.prediction === 'Diabetic' ? 'positive' : 'negative'}`;

        } catch (error) {
            predictionResult.textContent = `Error: ${error.message}. Please ensure the backend is running.`
            predictionResult.className = `result`;
            console.error('Error during prediction:', error);
        }
    });
});

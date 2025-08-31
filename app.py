# app.py - Flask MQTT Forest Fire Prediction System
from flask import Flask, render_template, request, jsonify
from flask_mqtt import Mqtt
import json
import pickle
import bz2
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sqlite3
import threading
import time
from sklearn.preprocessing import StandardScaler
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


app = Flask(__name__)

# MQTT Configuration
app.config['MQTT_BROKER_URL'] = 'test.mosquitto.org'  # MQTT broker
app.config['MQTT_BROKER_PORT'] = 1883
app.config['MQTT_USERNAME'] = ''  # Add if authentication required
app.config['MQTT_PASSWORD'] = ''  # Add if authentication required
app.config['MQTT_KEEPALIVE'] = 60
app.config['MQTT_TLS_ENABLED'] = False

mqtt = Mqtt(app)

# Global variables for storing sensor data and model
latest_sensor_data = {
    'temperature': None,
    'humidity': None,
    'rainfall': None,
    'timestamp': None,
    'prediction': None,
    'confidence': None
}

model = None
scaler = None

# Database setup
def init_db():
    conn = sqlite3.connect('sensor_data.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            temperature REAL,
            humidity REAL,
            rainfall REAL,
            prediction INTEGER,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

# Load the trained model
def load_model():
    global model, scaler
    try:
        # Load your trained model (adjust path as needed)
        with bz2.BZ2File('Primary_Features_Classification.pkl', 'rb') as file:
            model_data = pickle.load(file)
            model = model_data['model']
            # Create scaler with same features
            scaler = StandardScaler()
            # You'll need to fit this with your training data statistics
            # For now, using approximate values from your dataset
            scaler.mean_ = np.array([32.0, 55.0, 2.0])  # Approximate means
            scaler.scale_ = np.array([5.0, 15.0, 3.0])   # Approximate scales
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

# Make prediction
def predict_fire_risk(temperature, humidity, rainfall):
    global model, scaler
    if model is None or scaler is None:
        return None, None
    
    try:
        # Prepare input data
        input_data = np.array([[temperature, humidity, rainfall]])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        confidence = model.predict_proba(input_scaled)[0].max()
        
        return int(prediction), float(confidence)
    except Exception as e:
        print(f"Prediction error: {e}")
        return None, None
    
#  send gmail to office   
def send_fire_alert_email(data):
    sender_email = "wildfire.office.sl@gmail.com"
    receiver_email = "d.niluminda@gmail.com"
    app_password = "xjoq cpln wxzf jnfv"  # Use App Password from Gmail

    message = MIMEMultipart("alternative")
    message["Subject"] = "🔥 Forest Fire Alert!"
    message["From"] = sender_email
    message["To"] = receiver_email

    text = f"""
    🚨 Fire Risk Detected!

    Details:
    Temperature: {data['temperature']} °C
    Humidity: {data['humidity']} %
    Rainfall: {data['rainfall']} mm
    Prediction: {data['prediction']}
    Confidence: {round(data['confidence'] * 100, 2)}%
    Timestamp: {data['timestamp']}
    """

    message.attach(MIMEText(text, "plain"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, app_password)
            server.sendmail(sender_email, receiver_email, message.as_string())
        print("✅ Fire alert email sent successfully.")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")


# MQTT Event Handlers
@mqtt.on_connect()
def handle_connect(client, userdata, flags, rc):
    print(f"Connected to MQTT broker with result code {rc}")
    mqtt.subscribe('lora/data')           # Real LoRa temp & humidity
    mqtt.subscribe('sensors/rainfall')    # Rainfall from test topic

@mqtt.on_message()
def handle_mqtt_message(client, userdata, message):
    global latest_sensor_data
    topic = message.topic

    try:
        payload_text = message.payload.decode()
        timestamp = datetime.now()

        # Try JSON first; if it fails, we'll still use raw payload for rainfall
        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError:
            payload = None

        if topic == 'lora/data':
            if not isinstance(payload, dict):
                print("Invalid JSON on lora/data")
                return

            raw_values = str(payload.get('d', "")).split(',')
            if len(raw_values) >= 3:
                try:
                    temp = float(raw_values[0].split()[-1])  # after the leading ID
                    hum = float(raw_values[1].strip())
                except ValueError:
                    print("Invalid temperature/humidity in payload")
                    return

                latest_sensor_data['temperature'] = temp
                latest_sensor_data['humidity'] = hum
                latest_sensor_data['rssi'] = payload.get('r')
                latest_sensor_data['signal'] = payload.get('s')
                latest_sensor_data['timestamp'] = timestamp

        elif topic == 'sensors/rainfall':
            # Accept any of:
            # 1) {"value": 5.0}
            # 2) 5.0
            # 3) "5.0"
            rain_val = None
            if isinstance(payload, dict) and 'value' in payload:
                rain_val = payload['value']
            else:
                # payload not JSON or JSON without 'value'; try raw text
                rain_val = payload_text

            try:
                latest_sensor_data['rainfall'] = float(rain_val)
                latest_sensor_data['timestamp'] = timestamp
            except (TypeError, ValueError):
                print(f"Invalid rainfall value: {rain_val}")
                return

        # Only proceed if we truly have non-None values
        if all(latest_sensor_data.get(k) is not None for k in ['temperature', 'humidity', 'rainfall']):
            prediction, confidence = predict_fire_risk(
                latest_sensor_data['temperature'],
                latest_sensor_data['humidity'],
                latest_sensor_data['rainfall']
            )
            latest_sensor_data['prediction'] = prediction
            latest_sensor_data['confidence'] = confidence

            save_sensor_data(latest_sensor_data)

            if prediction == 1:
                send_fire_alert_email(latest_sensor_data)

    except Exception as e:
        print(f"Error processing message on {topic}: {e}")

def save_sensor_data(data):
    try:
        conn = sqlite3.connect('sensor_data.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO sensor_readings 
            (timestamp, temperature, humidity, rainfall, prediction, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            data['timestamp'],
            data['temperature'],
            data['humidity'], 
            data['rainfall'],
            data['prediction'],
            data['confidence']
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database error: {e}")

# Web Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/manual_input', methods=['POST'])
def manual_input():
    try:
        data = request.json
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        rainfall = float(data['rainfall'])

        # Validate ranges based on your dataset
        if not (22 <= temperature <= 42):
            return jsonify({'error': 'Temperature must be between 22-42°C'}), 400
        if not (21 <= humidity <= 90):
            return jsonify({'error': 'Humidity must be between 21-90%'}), 400
        if not (0 <= rainfall <= 16.8):
            return jsonify({'error': 'Rainfall must be between 0-16.8mm'}), 400

        prediction, confidence = predict_fire_risk(temperature, humidity, rainfall)

        if prediction is not None:
            latest_sensor_data.update({
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'timestamp': datetime.now(),
                'prediction': prediction,
                'confidence': confidence
            })

            save_sensor_data(latest_sensor_data)

            if prediction == 1:
                send_fire_alert_email(latest_sensor_data)

            return jsonify({
                'prediction': prediction,
                'confidence': confidence,
                'risk_level': 'HIGH FIRE RISK' if prediction == 1 else 'LOW FIRE RISK'
            })
        else:
            return jsonify({'error': 'Model prediction failed'}), 500

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/current_data')
def current_data():
    return jsonify(latest_sensor_data)

@app.route('/historical_data')
def historical_data():
    try:
        conn = sqlite3.connect('sensor_data.db')
        cursor = conn.cursor()
        
        # Get last 24 hours of data
        since = datetime.now() - timedelta(hours=24)
        cursor.execute('''
            SELECT timestamp, temperature, humidity, rainfall, prediction, confidence
            FROM sensor_readings 
            WHERE timestamp > ?
            ORDER BY timestamp DESC
            LIMIT 100
        ''', (since,))
        
        data = []
        for row in cursor.fetchall():
            data.append({
                'timestamp': row[0],
                'temperature': row[1],
                'humidity': row[2],
                'rainfall': row[3],
                'prediction': row[4],
                'confidence': row[5]
            })
        
        conn.close()
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/statistics')
def statistics():
    try:
        conn = sqlite3.connect('sensor_data.db')
        cursor = conn.cursor()
        
        # Get statistics for last 24 hours
        since = datetime.now() - timedelta(hours=24)
        cursor.execute('''
            SELECT 
                AVG(temperature) as avg_temp,
                AVG(humidity) as avg_humidity,
                AVG(rainfall) as avg_rainfall,
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as fire_alerts,
                COUNT(*) as total_readings
            FROM sensor_readings 
            WHERE timestamp > ?
        ''', (since,))
        
        row = cursor.fetchone()
        stats = {
            'avg_temperature': round(row[0], 2) if row[0] else 0,
            'avg_humidity': round(row[1], 2) if row[1] else 0,
            'avg_rainfall': round(row[2], 2) if row[2] else 0,
            'fire_alerts': row[3] if row[3] else 0,
            'total_readings': row[4] if row[4] else 0
        }
        
        conn.close()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Simulated sensor data generator (for testing)
def simulate_sensor_data():
    """Generate simulated rainfall for testing"""
    import random
    while True:
        try:
            simulated_rainfall = round(random.uniform(0, 16.8), 1)
            # Publish ONLY rainfall to the subscribed topic
            mqtt.publish('sensors/rainfall', json.dumps({"value": simulated_rainfall}))
            time.sleep(30)
        except Exception as e:
            print(f"Simulation error: {e}")
            time.sleep(30)


if __name__ == '__main__':
    # Initialize database
    init_db()
    
    # Load the trained model
    load_model()
    
    # Start simulation thread (remove in production)
    simulation_thread = threading.Thread(target=simulate_sensor_data)
    simulation_thread.daemon = True
    simulation_thread.start()
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
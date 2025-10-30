import numpy as np
import pandas as pd
import time
import threading
from datetime import datetime

class HeartSensorSimulator:
    def __init__(self):
        self.sensor_data = {}
        self.is_running = False
        self.callbacks = []
    
    def add_callback(self, callback):
        """Add callback function for real-time data updates"""
        self.callbacks.append(callback)
    
    def simulate_heart_sensor(self, patient_profile):
        """Simulate heart sensor data based on patient profile"""
        base_heart_rate = 70
        
        # Adjust base heart rate based on profile
        if patient_profile['age'] > 60:
            base_heart_rate += 5
        if patient_profile['activity_level'] == 'high':
            base_heart_rate += 20
        elif patient_profile['activity_level'] == 'low':
            base_heart_rate -= 10
        
        # Simulate realistic heart rate variability
        variability = np.random.normal(0, 10)
        current_hr = max(40, min(180, base_heart_rate + variability))
        
        # Simulate ECG-like signal
        time_points = 1800  # 30 minutes of data at 1Hz
        t = np.linspace(0, 30 * 60, time_points)
        
        # Simulate different heart conditions
        if patient_profile['has_heart_disease']:
            # Abnormal patterns for heart disease
            base_signal = np.sin(2 * np.pi * current_hr / 60 * t)
            noise = np.random.normal(0, 0.2, time_points)
            arrhythmia = 0.3 * np.sin(2 * np.pi * 0.5 * t)  # Irregular rhythm
            signal = base_signal + noise + arrhythmia
        else:
            # Normal heart rhythm
            base_signal = np.sin(2 * np.pi * current_hr / 60 * t)
            noise = np.random.normal(0, 0.1, time_points)
            signal = base_signal + noise
        
        return {
            'timestamp': datetime.now(),
            'heart_rate': current_hr,
            'heart_rate_variability': np.std(signal[:100]),  # SD of first 100 points
            'ecg_signal': signal,
            'blood_pressure_systolic': np.random.randint(110, 160),
            'blood_pressure_diastolic': np.random.randint(70, 100),
            'blood_oxygen': np.random.randint(95, 100),
            'respiratory_rate': np.random.randint(12, 20)
        }
    
    def start_simulation(self, patient_profile, update_interval=2):
        """Start continuous sensor simulation"""
        self.is_running = True
        
        def simulation_loop():
            while self.is_running:
                sensor_readings = self.simulate_heart_sensor(patient_profile)
                self.sensor_data = sensor_readings
                
                # Notify callbacks
                for callback in self.callbacks:
                    callback(sensor_readings)
                
                time.sleep(update_interval)
        
        thread = threading.Thread(target=simulation_loop)
        thread.daemon = True
        thread.start()
    
    def stop_simulation(self):
        """Stop the sensor simulation"""
        self.is_running = False
    
    def get_current_readings(self):
        """Get current sensor readings"""
        return self.sensor_data

class PatientProfile:
    def __init__(self, age=45, gender=1, has_heart_disease=False, activity_level='medium'):
        self.age = age
        self.gender = gender  # 0: Female, 1: Male
        self.has_heart_disease = has_heart_disease
        self.activity_level = activity_level  # 'low', 'medium', 'high'
    
    def to_dict(self):
        return {
            'age': self.age,
            'gender': self.gender,
            'has_heart_disease': self.has_heart_disease,
            'activity_level': self.activity_level
        }
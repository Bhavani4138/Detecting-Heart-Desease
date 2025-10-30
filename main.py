import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from data_loader import HeartDataLoader
from model_trainer import HeartDiseasePredictor
from sensor_simulator import HeartSensorSimulator, PatientProfile
from real_time_predictor import RealTimeHeartPredictor, RealTimeVisualizer

def main():
    print("=== Comprehensive Heart Disease Prediction System ===")
    print("Loading data and training models...")
    
    # Step 1: Load and prepare data
    data_loader = HeartDataLoader()
    X_train, X_test, y_train, y_test, feature_names = data_loader.get_train_test_split()
    
    # Step 2: Train models
    predictor = HeartDiseasePredictor()
    results = predictor.train_models(X_train, X_test, y_train, y_test)
    
    # Step 3: Evaluate model
    predictor.evaluate_model(X_test, y_test)
    
    # Step 4: Show feature importance
    feature_importance = predictor.get_feature_importance(feature_names)
    if feature_importance is not None:
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10))
    
    # Step 5: Save model
    predictor.save_model('models/heart_disease_model.pkl')
    
    # Step 6: Demonstrate real-time prediction
    print("\n=== Starting Real-time Sensor Simulation ===")
    
    # Create patient profile
    patient = PatientProfile(age=58, gender=1, has_heart_disease=False, activity_level='medium')
    
    # Initialize sensor simulator
    sensor_simulator = HeartSensorSimulator()
    
    # Initialize real-time predictor
    real_time_predictor = RealTimeHeartPredictor(
        predictor.best_model, 
        data_loader.scaler, 
        feature_names
    )
    
    # Initialize visualizer
    visualizer = RealTimeVisualizer(real_time_predictor)
    
    def sensor_callback(sensor_data):
        """Callback function for new sensor data"""
        probability, risk_level = real_time_predictor.predict_risk(sensor_data, patient.to_dict())
        
        print(f"\nTimestamp: {sensor_data['timestamp'].strftime('%H:%M:%S')}")
        print(f"Heart Rate: {sensor_data['heart_rate']} BPM")
        print(f"Blood Pressure: {sensor_data['blood_pressure_systolic']}/{sensor_data['blood_pressure_diastolic']}")
        print(f"Risk Probability: {probability:.3f}")
        print(f"Risk Level: {risk_level}")
        print(f"Trend: {real_time_predictor.get_risk_trend()}")
        print("-" * 50)
    
    # Register callback
    sensor_simulator.add_callback(sensor_callback)
    
    # Start sensor simulation
    sensor_simulator.start_simulation(patient.to_dict())
    
    print("Real-time monitoring started. Press Ctrl+C to stop.")
    
    try:
        # Start visualization in separate thread
        import threading
        vis_thread = threading.Thread(target=visualizer.start_visualization)
        vis_thread.daemon = True
        vis_thread.start()
        
        # Keep main thread alive
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nStopping simulation...")
        sensor_simulator.stop_simulation()

if __name__ == "__main__":
    main()
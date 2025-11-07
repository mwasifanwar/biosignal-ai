# main.py
import argparse
import sys
import os
import numpy as np
import json

from src.core.eeg_processor import EEGProcessor
from src.core.fmri_analyzer import fMRIAnalyzer
from src.core.neural_decoder import NeuralDecoder
from src.core.bci_controller import BCIController
from src.utils.data_loader import NeuralDataLoader
from src.utils.visualization import NeuralVisualizer

def main():
    parser = argparse.ArgumentParser(description="BioSignal AI: Neural Interface Decoding")
    
    parser.add_argument("--analyze-eeg", type=str, help="Analyze EEG data file")
    parser.add_argument("--analyze-fmri", type=str, help="Analyze fMRI data file")
    parser.add_argument("--decode-intent", type=str, help="Decode neural intent from data")
    parser.add_argument("--bci-control", type=str, help="Start BCI control interface")
    parser.add_argument("--predict-neurological", type=str, help="Predict neurological conditions")
    parser.add_argument("--data-type", type=str, default="eeg", help="Type of neural data")
    parser.add_argument("--output", type=str, help="Output directory for results")
    parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    
    args = parser.parse_args()
    
    data_loader = NeuralDataLoader()
    visualizer = NeuralVisualizer()
    
    if args.analyze_eeg:
        try:
            eeg_data = data_loader.load_eeg_data(args.analyze_eeg)
            raw_data = eeg_data['data']
            
            eeg_processor = EEGProcessor(sampling_rate=256)
            processed = eeg_processor.preprocess_eeg(raw_data)
            
            print("EEG Analysis Results:")
            print(f"Data Shape: {raw_data.shape}")
            print(f"Pattern Type: {processed.get('pattern_type', 'N/A')}")
            print(f"Quality Score: {processed['quality_metrics']['average_snr']:.2f} dB")
            
            features = processed['features']
            print(f"Extracted {len(features)} feature types")
            
            if args.visualize and args.output:
                fig1 = visualizer.plot_eeg_signals(processed['normalized_data'][:8])
                fig2 = visualizer.plot_topographic_map(
                    np.mean(features['band_powers']['alpha'], axis=1)
                )
                
                visualizer.save_plot(fig1, f"{args.output}_eeg_signals.png")
                visualizer.save_plot(fig2, f"{args.output}_topographic_map.png")
                print(f"Visualizations saved to {args.output}_*.png")
            
            if args.output:
                results = {
                    'processing_results': processed,
                    'analysis_summary': {
                        'data_shape': raw_data.shape,
                        'quality_metrics': processed['quality_metrics'],
                        'feature_summary': {k: v.shape for k, v in features.items()}
                    }
                }
                data_loader.save_processed_data(results, f"{args.output}_eeg_analysis.pkl")
                print(f"Results saved to {args.output}_eeg_analysis.pkl")
        
        except Exception as e:
            print(f"Error analyzing EEG data: {e}")
    
    elif args.analyze_fmri:
        try:
            fmri_data = data_loader.load_fmri_data(args.analyze_fmri)
            raw_data = fmri_data['data']
            
            fmri_analyzer = fMRIAnalyzer()
            fmri_dict = {'data': raw_data, 'affine': np.eye(4), 'header': {}}
            
            networks = fmri_analyzer.extract_brain_networks(fmri_dict)
            
            print("fMRI Network Analysis Results:")
            print(f"Data Shape: {raw_data.shape}")
            print(f"Network Metrics: {networks['network_metrics']}")
            print(f"Number of ROIs: {len(networks['time_series'])}")
            
            if args.visualize and args.output:
                connectivity_matrix = networks['functional_connectivity']
                fig = visualizer.plot_connectivity_matrix(connectivity_matrix)
                visualizer.save_plot(fig, f"{args.output}_connectivity_matrix.png")
                print(f"Connectivity matrix saved to {args.output}_connectivity_matrix.png")
            
            if args.output:
                results = {
                    'network_analysis': networks,
                    'summary': {
                        'data_shape': raw_data.shape,
                        'network_metrics': networks['network_metrics']
                    }
                }
                data_loader.save_processed_data(results, f"{args.output}_fmri_analysis.pkl")
                print(f"Results saved to {args.output}_fmri_analysis.pkl")
        
        except Exception as e:
            print(f"Error analyzing fMRI data: {e}")
    
    elif args.decode_intent:
        try:
            neural_data = data_loader.load_eeg_data(args.decode_intent)
            raw_data = neural_data['data']
            
            decoder = NeuralDecoder(model_type=args.data_type)
            intent_results = decoder.decode_intent(raw_data, model_type="ensemble")
            
            print("Neural Intent Decoding Results:")
            print(f"Predicted Intent: {intent_results['predicted_intent']}")
            print(f"Confidence: {intent_results['confidence']:.3f}")
            print(f"Probabilities: {intent_results['probabilities']}")
            
            cognitive_state = decoder.analyze_cognitive_state(raw_data)
            print(f"Cognitive State: {cognitive_state}")
            
            if args.output:
                results = {
                    'intent_prediction': intent_results,
                    'cognitive_analysis': cognitive_state
                }
                with open(f"{args.output}_intent_results.json", 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Results saved to {args_output}_intent_results.json")
        
        except Exception as e:
            print(f"Error decoding neural intent: {e}")
    
    elif args.bci_control:
        try:
            bci_controller = BCIController(interface_type=args.data_type)
            
            if args.bci_control == "start":
                success = bci_controller.start_interface()
                if success:
                    print("BCI interface started successfully")
                    print("Press Ctrl+C to stop")
                    
                    try:
                        while True:
                            status = bci_controller.get_system_status()
                            print(f"BCI Status: {status}")
                            
                            import time
                            time.sleep(5)
                    
                    except KeyboardInterrupt:
                        bci_controller.stop_interface()
                        print("BCI interface stopped")
                
                else:
                    print("BCI interface already running")
            
            elif args.bci_control == "calibrate":
                synthetic_data = data_loader.create_synthetic_eeg_data(num_samples=100)
                calibration_data = [
                    (synthetic_data['data'][i], synthetic_data['labels'][i]) 
                    for i in range(len(synthetic_data['data']))
                ]
                
                results = bci_controller.calibrate_system(calibration_data)
                print(f"Calibration Results: {results}")
        
        except Exception as e:
            print(f"Error in BCI control: {e}")
    
    elif args.predict_neurological:
        try:
            neural_data = data_loader.load_eeg_data(args.predict_neurological)
            raw_data = neural_data['data']
            
            bci_controller = BCIController(interface_type=args.data_type)
            predictions = bci_controller.predict_neurological_condition(raw_data)
            
            print("Neurological Condition Predictions:")
            for condition, risk in predictions.items():
                print(f"{condition}: {risk:.3f}")
            
            if args.visualize and args.output:
                fig = visualizer.plot_neurological_predictions(predictions)
                visualizer.save_plot(fig, f"{args.output}_neurological_predictions.png")
                print(f"Predictions visualization saved to {args.output}_neurological_predictions.png")
            
            if args.output:
                with open(f"{args.output}_neurological_predictions.json", 'w') as f:
                    json.dump(predictions, f, indent=2)
                print(f"Predictions saved to {args.output}_neurological_predictions.json")
        
        except Exception as e:
            print(f"Error predicting neurological conditions: {e}")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
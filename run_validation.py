#!/usr/bin/env python3
"""
Main script to run SMS category validation

This script provides a simple interface to run validation on your SMS data.
It supports both basic and advanced validation approaches.
"""

import pandas as pd
import argparse
import sys
from pathlib import Path
from sms_category_validator import SMSCategoryValidator
from advanced_validator import AdvancedSMSCategoryValidator


def load_data(file_path: str, sms_col: str = 'sms', category_col: str = 'category') -> pd.DataFrame:
    """Load SMS data from CSV file"""
    try:
        df = pd.read_csv(file_path)
        
        # Check if required columns exist
        if sms_col not in df.columns:
            raise ValueError(f"SMS column '{sms_col}' not found in data")
        if category_col not in df.columns:
            raise ValueError(f"Category column '{category_col}' not found in data")
        
        print(f"Successfully loaded {len(df)} SMS messages from {file_path}")
        return df
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)


def run_basic_validation(df: pd.DataFrame, sms_col: str, category_col: str):
    """Run basic keyword-based validation"""
    print("\n" + "="*60)
    print("RUNNING BASIC VALIDATION")
    print("="*60)
    
    validator = SMSCategoryValidator()
    results = validator.validate_categories(df, sms_col, category_col)
    
    # Generate and display report
    report = validator.generate_report(results)
    print(report)
    
    # Save results
    detailed_df = pd.DataFrame(results['detailed_results'])
    detailed_df.to_csv('/workspace/basic_validation_results.csv', index=False)
    
    with open('/workspace/basic_validation_report.txt', 'w') as f:
        f.write(report)
    
    print(f"\nResults saved:")
    print(f"- basic_validation_results.csv")
    print(f"- basic_validation_report.txt")
    
    return results


def run_advanced_validation(df: pd.DataFrame, sms_col: str, category_col: str):
    """Run advanced ML-based validation"""
    print("\n" + "="*60)
    print("RUNNING ADVANCED VALIDATION")
    print("="*60)
    
    validator = AdvancedSMSCategoryValidator()
    
    # Train ML models
    print("Training machine learning models...")
    validator.train_ml_models(df, sms_col, category_col)
    
    # Run comprehensive validation
    results = validator.comprehensive_validation(df, sms_col, category_col)
    
    # Generate advanced report
    report = validator.generate_advanced_report(results)
    print(report)
    
    # Create visualizations
    print("\nCreating visualizations...")
    validator.create_visualizations(results)
    
    # Save results
    detailed_df = pd.DataFrame(results['detailed_results'])
    detailed_df.to_csv('/workspace/advanced_validation_results.csv', index=False)
    
    with open('/workspace/advanced_validation_report.txt', 'w') as f:
        f.write(report)
    
    print(f"\nResults saved:")
    print(f"- advanced_validation_results.csv")
    print(f"- advanced_validation_report.txt")
    print(f"- validation_analysis.png")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='SMS Category Validation Tool')
    parser.add_argument('--data', '-d', 
                       help='Path to CSV file containing SMS data')
    parser.add_argument('--sms-col', default='sms',
                       help='Name of SMS text column (default: sms)')
    parser.add_argument('--category-col', default='category',
                       help='Name of category column (default: category)')
    parser.add_argument('--mode', choices=['basic', 'advanced', 'both'], 
                       default='both',
                       help='Validation mode (default: both)')
    parser.add_argument('--sample', action='store_true',
                       help='Use sample data instead of loading from file')
    
    args = parser.parse_args()
    
    print("SMS Category Validation Tool")
    print("=" * 40)
    
    # Load data
    if args.sample:
        print("Using sample data...")
        if args.mode == 'advanced':
            from advanced_validator import create_sample_data
            df = create_sample_data()
        else:
            from sms_category_validator import create_sample_data
            df = create_sample_data()
    elif args.data:
        df = load_data(args.data, args.sms_col, args.category_col)
    else:
        print("Error: Either --data or --sample must be specified")
        sys.exit(1)
    
    # Run validation based on mode
    if args.mode in ['basic', 'both']:
        run_basic_validation(df, args.sms_col, args.category_col)
    
    if args.mode in ['advanced', 'both']:
        run_advanced_validation(df, args.sms_col, args.category_col)
    
    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
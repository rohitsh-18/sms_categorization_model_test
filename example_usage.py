#!/usr/bin/env python3
"""
Example usage of SMS Category Validation Script

This script demonstrates how to use the validation tools with your own data.
"""

import pandas as pd
from sms_category_validator import SMSCategoryValidator
from advanced_validator import AdvancedSMSCategoryValidator


def example_with_your_data():
    """Example of how to use the validator with your own data"""
    
    # Example 1: Create sample data that mimics your DLI SMS gold table
    sample_sms_data = [
        ("Hey, can we meet tomorrow at 2 PM?", "Personal - Meeting"),
        ("I love you so much, honey", "Personal - Romantic"),
        ("What's up? How are you?", "Personal - Direct message number to number"),
        ("Special offer! 50% off on all items", "Promotional - All Promotional Messages"),
        ("Your payment of $100 has been processed", "Transactional - Financial"),
        ("Your OTP is 123456", "Transactional - OTP"),
        ("Doctor appointment scheduled for next week", "Transactional - Health care related"),
        ("Random text with no clear category", "Personal - Direct message number to number"),
    ]
    
    # Convert to DataFrame (this is what you'd load from your CSV)
    df = pd.DataFrame(sample_sms_data, columns=['sms', 'category'])
    
    print("Sample SMS Data:")
    print(df)
    print("\n" + "="*60)
    
    # Example 2: Basic validation
    print("RUNNING BASIC VALIDATION")
    print("="*60)
    
    validator = SMSCategoryValidator()
    results = validator.validate_categories(df, sms_col='sms', category_col='category')
    
    # Display key results
    print(f"Total SMS messages: {results['total_sms']}")
    print(f"Level 1 Accuracy: {results['level1_accuracy']:.2%}")
    print(f"Level 2 Accuracy: {results['level2_accuracy']:.2%}")
    print(f"Overall Accuracy: {results['overall_accuracy']:.2%}")
    
    # Show incorrect predictions
    incorrect = [r for r in results['detailed_results'] if not r['overall_correct']]
    if incorrect:
        print(f"\nIncorrect Predictions ({len(incorrect)}):")
        for i, result in enumerate(incorrect):
            print(f"{i+1}. SMS: {result['sms_text']}")
            print(f"   Assigned: {result['assigned_level1']} -> {result['assigned_level2']}")
            print(f"   Predicted: {result['predicted_level1']} -> {result['predicted_level2']}")
    
    print("\n" + "="*60)
    
    # Example 3: Advanced validation
    print("RUNNING ADVANCED VALIDATION")
    print("="*60)
    
    advanced_validator = AdvancedSMSCategoryValidator()
    
    # Train ML models
    print("Training ML models...")
    advanced_validator.train_ml_models(df, 'sms', 'category')
    
    # Run comprehensive validation
    advanced_results = advanced_validator.comprehensive_validation(df, 'sms', 'category')
    
    # Display comparison
    print("Method Comparison:")
    print(f"Keyword-based Accuracy: {advanced_results['keyword_results']['overall_accuracy']:.2%}")
    print(f"ML-based Accuracy: {advanced_results['ml_results']['overall_accuracy']:.2%}")
    print(f"Agreement Rate: {advanced_results['comparison']['agreement_rate']:.2%}")
    
    return results, advanced_results


def load_from_csv_example():
    """Example of how to load data from CSV file"""
    
    # This is how you would load your actual DLI SMS gold table data
    try:
        # Replace 'your_sms_data.csv' with the actual path to your CSV file
        # df = pd.read_csv('your_sms_data.csv')
        
        # For this example, we'll create a sample CSV file
        sample_data = [
            ("Meeting at 3 PM today", "Personal - Meeting"),
            ("Love you, see you soon", "Personal - Romantic"),
            ("Hey, how are you?", "Personal - Direct message number to number"),
            ("50% off sale this weekend!", "Promotional - All Promotional Messages"),
            ("Payment received: $250", "Transactional - Financial"),
            ("Your code is 789012", "Transactional - OTP"),
            ("Lab results are ready", "Transactional - Health care related"),
        ]
        
        df = pd.DataFrame(sample_data, columns=['sms', 'category'])
        df.to_csv('sample_sms_data.csv', index=False)
        print("Created sample_sms_data.csv")
        
        # Now load it back
        df_loaded = pd.read_csv('sample_sms_data.csv')
        print(f"Loaded {len(df_loaded)} SMS messages from CSV")
        
        return df_loaded
        
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None


def main():
    """Main example function"""
    print("SMS Category Validation - Example Usage")
    print("=" * 50)
    
    # Example 1: Using sample data
    print("\n1. Using sample data:")
    basic_results, advanced_results = example_with_your_data()
    
    # Example 2: Loading from CSV
    print("\n2. Loading from CSV:")
    df_csv = load_from_csv_example()
    
    if df_csv is not None:
        print("CSV data loaded successfully!")
        print("You can now run validation on this data:")
        print("python3 run_validation.py --data sample_sms_data.csv --mode both")
    
    print("\n" + "="*50)
    print("Example completed!")
    print("\nTo use with your own data:")
    print("1. Save your DLI SMS gold table as a CSV file")
    print("2. Make sure it has 'sms' and 'category' columns")
    print("3. Run: python3 run_validation.py --data your_file.csv --mode both")


if __name__ == "__main__":
    main()
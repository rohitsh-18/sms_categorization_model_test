#!/usr/bin/env python3
"""
SMS Category Validation Script

This script validates SMS category assignments by comparing predicted categories
with expected categories based on SMS content analysis. It provides multiple
validation approaches including keyword-based matching and accuracy metrics.

Categories:
Level 1 - Personal
    Level 2 - Meeting
    Level 2 - Romantic  
    Level 2 - Direct message number to number

Level 1 - Promotional
    Level 2 - All Promotional Messages

Level 1 - Transactional
    Level 2 - Financial
    Level 2 - OTP
    Level 2 - Health care related
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class SMSCategoryValidator:
    """SMS Category Validation Class"""
    
    def __init__(self):
        self.categories = {
            'Personal': {
                'Meeting': [
                    'meeting', 'appointment', 'schedule', 'calendar', 'conference',
                    'call', 'discussion', 'briefing', 'session', 'interview',
                    'lunch', 'dinner', 'coffee', 'catch up', 'sync'
                ],
                'Romantic': [
                    'love', 'honey', 'darling', 'sweetheart', 'baby', 'dear',
                    'miss you', 'kiss', 'hug', 'valentine', 'anniversary',
                    'date', 'romantic', 'heart', 'forever', 'together'
                ],
                'Direct message number to number': [
                    'hey', 'hi', 'hello', 'whats up', 'how are you', 'how r u',
                    'text me', 'call me', 'message me', 'reply', 'answer',
                    'quick question', 'just checking', 'random', 'bored'
                ]
            },
            'Promotional': {
                'All Promotional Messages': [
                    'offer', 'sale', 'discount', 'deal', 'promotion', 'special',
                    'limited time', 'exclusive', 'buy now', 'shop', 'store',
                    'advertisement', 'ad', 'marketing', 'campaign', 'launch',
                    'new product', 'upgrade', 'subscription', 'membership',
                    'free trial', 'bonus', 'cashback', 'reward', 'prize'
                ]
            },
            'Transactional': {
                'Financial': [
                    'payment', 'transaction', 'bank', 'account', 'balance',
                    'deposit', 'withdrawal', 'transfer', 'credit', 'debit',
                    'invoice', 'bill', 'receipt', 'refund', 'charge',
                    'loan', 'mortgage', 'investment', 'stock', 'trading',
                    'salary', 'wage', 'income', 'expense', 'budget'
                ],
                'OTP': [
                    'otp', 'verification code', 'pin', 'code', 'password',
                    'security code', 'authentication', 'verify', 'confirm',
                    'login', 'access', 'unlock', 'reset', 'activate',
                    'one time password', 'temporary code', 'auth code'
                ],
                'Health care related': [
                    'doctor', 'hospital', 'clinic', 'medical', 'health',
                    'appointment', 'prescription', 'medicine', 'treatment',
                    'test results', 'lab', 'xray', 'scan', 'surgery',
                    'emergency', 'ambulance', 'nurse', 'patient', 'care',
                    'insurance', 'claim', 'coverage', 'benefits'
                ]
            }
        }
        
        # Compile regex patterns for better performance
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for each category"""
        self.patterns = {}
        for level1, level2_dict in self.categories.items():
            self.patterns[level1] = {}
            for level2, keywords in level2_dict.items():
                # Create case-insensitive pattern
                pattern = '|'.join(re.escape(keyword) for keyword in keywords)
                self.patterns[level1][level2] = re.compile(pattern, re.IGNORECASE)
    
    def predict_category_keyword_based(self, sms_text: str) -> Tuple[str, str, float]:
        """
        Predict category based on keyword matching
        
        Args:
            sms_text: SMS message text
            
        Returns:
            Tuple of (level1_category, level2_category, confidence_score)
        """
        sms_lower = sms_text.lower()
        best_match = None
        best_score = 0
        
        for level1, level2_dict in self.patterns.items():
            for level2, pattern in level2_dict.items():
                matches = pattern.findall(sms_text)
                if matches:
                    # Calculate confidence based on number of matches and text length
                    confidence = len(matches) / len(sms_text.split()) if sms_text.split() else 0
                    if confidence > best_score:
                        best_score = confidence
                        best_match = (level1, level2)
        
        if best_match:
            return best_match[0], best_match[1], best_score
        else:
            return "Unknown", "Unknown", 0.0
    
    def validate_categories(self, df: pd.DataFrame, sms_col: str = 'sms', 
                          category_col: str = 'category') -> Dict:
        """
        Validate assigned categories against SMS content
        
        Args:
            df: DataFrame with SMS and category columns
            sms_col: Name of SMS text column
            category_col: Name of category column
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'total_sms': len(df),
            'correct_predictions': 0,
            'incorrect_predictions': 0,
            'accuracy': 0.0,
            'detailed_results': [],
            'category_accuracy': {},
            'confusion_matrix': None,
            'classification_report': None
        }
        
        # Parse categories from the data
        df['parsed_level1'] = df[category_col].apply(self._parse_level1_category)
        df['parsed_level2'] = df[category_col].apply(self._parse_level2_category)
        
        # Predict categories using keyword-based approach
        predictions = df[sms_col].apply(self.predict_category_keyword_based)
        df['predicted_level1'] = [p[0] for p in predictions]
        df['predicted_level2'] = [p[1] for p in predictions]
        df['confidence'] = [p[2] for p in predictions]
        
        # Calculate accuracy
        level1_correct = (df['parsed_level1'] == df['predicted_level1']).sum()
        level2_correct = (df['parsed_level2'] == df['predicted_level2']).sum()
        
        results['level1_accuracy'] = level1_correct / len(df)
        results['level2_accuracy'] = level2_correct / len(df)
        results['overall_accuracy'] = (level1_correct + level2_correct) / (2 * len(df))
        
        # Detailed results
        for idx, row in df.iterrows():
            result = {
                'sms_id': idx,
                'sms_text': row[sms_col][:100] + '...' if len(row[sms_col]) > 100 else row[sms_col],
                'assigned_level1': row['parsed_level1'],
                'assigned_level2': row['parsed_level2'],
                'predicted_level1': row['predicted_level1'],
                'predicted_level2': row['predicted_level2'],
                'confidence': row['confidence'],
                'level1_correct': row['parsed_level1'] == row['predicted_level1'],
                'level2_correct': row['parsed_level2'] == row['predicted_level2'],
                'overall_correct': (row['parsed_level1'] == row['predicted_level1'] and 
                                  row['parsed_level2'] == row['predicted_level2'])
            }
            results['detailed_results'].append(result)
        
        # Category-wise accuracy
        for category in df['parsed_level1'].unique():
            if pd.notna(category):
                cat_df = df[df['parsed_level1'] == category]
                accuracy = (cat_df['parsed_level1'] == cat_df['predicted_level1']).mean()
                results['category_accuracy'][category] = accuracy
        
        # Confusion matrix and classification report
        try:
            results['confusion_matrix'] = confusion_matrix(
                df['parsed_level1'], df['predicted_level1']
            )
            results['classification_report'] = classification_report(
                df['parsed_level1'], df['predicted_level1'], output_dict=True
            )
        except Exception as e:
            print(f"Warning: Could not generate confusion matrix: {e}")
        
        return results
    
    def _parse_level1_category(self, category_str: str) -> str:
        """Parse level 1 category from category string"""
        if pd.isna(category_str):
            return "Unknown"
        
        category_str = str(category_str).strip()
        
        if 'personal' in category_str.lower():
            return 'Personal'
        elif 'promotional' in category_str.lower():
            return 'Promotional'
        elif 'transactional' in category_str.lower():
            return 'Transactional'
        else:
            return 'Unknown'
    
    def _parse_level2_category(self, category_str: str) -> str:
        """Parse level 2 category from category string"""
        if pd.isna(category_str):
            return "Unknown"
        
        category_str = str(category_str).strip().lower()
        
        # Check for specific level 2 categories
        if 'meeting' in category_str:
            return 'Meeting'
        elif 'romantic' in category_str:
            return 'Romantic'
        elif 'direct message' in category_str or 'number to number' in category_str:
            return 'Direct message number to number'
        elif 'all promotional' in category_str or 'promotional' in category_str:
            return 'All Promotional Messages'
        elif 'financial' in category_str:
            return 'Financial'
        elif 'otp' in category_str:
            return 'OTP'
        elif 'health' in category_str or 'healthcare' in category_str:
            return 'Health care related'
        else:
            return 'Unknown'
    
    def generate_report(self, results: Dict, save_path: Optional[str] = None) -> str:
        """Generate a detailed validation report"""
        report = []
        report.append("=" * 80)
        report.append("SMS CATEGORY VALIDATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Overall statistics
        report.append("OVERALL STATISTICS:")
        report.append(f"Total SMS messages: {results['total_sms']}")
        report.append(f"Level 1 Accuracy: {results['level1_accuracy']:.2%}")
        report.append(f"Level 2 Accuracy: {results['level2_accuracy']:.2%}")
        report.append(f"Overall Accuracy: {results['overall_accuracy']:.2%}")
        report.append("")
        
        # Category-wise accuracy
        report.append("CATEGORY-WISE ACCURACY:")
        for category, accuracy in results['category_accuracy'].items():
            report.append(f"{category}: {accuracy:.2%}")
        report.append("")
        
        # Incorrect predictions
        incorrect = [r for r in results['detailed_results'] if not r['overall_correct']]
        if incorrect:
            report.append("INCORRECT PREDICTIONS (First 10):")
            for i, result in enumerate(incorrect[:10]):
                report.append(f"\n{i+1}. SMS: {result['sms_text']}")
                report.append(f"   Assigned: {result['assigned_level1']} -> {result['assigned_level2']}")
                report.append(f"   Predicted: {result['predicted_level1']} -> {result['predicted_level2']}")
                report.append(f"   Confidence: {result['confidence']:.2f}")
        
        # High confidence incorrect predictions (potential model issues)
        high_conf_incorrect = [r for r in incorrect if r['confidence'] > 0.5]
        if high_conf_incorrect:
            report.append(f"\nHIGH CONFIDENCE INCORRECT PREDICTIONS ({len(high_conf_incorrect)}):")
            report.append("These might indicate issues with the AI model or category definitions.")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {save_path}")
        
        return report_text


def create_sample_data() -> pd.DataFrame:
    """Create sample data for testing"""
    sample_data = [
        # Personal - Meeting
        ("Hey, can we schedule a meeting for tomorrow at 2 PM?", "Personal - Meeting"),
        ("Let's have a coffee discussion about the project", "Personal - Meeting"),
        ("Conference call at 3 PM today", "Personal - Meeting"),
        
        # Personal - Romantic
        ("I love you so much, honey", "Personal - Romantic"),
        ("Happy anniversary, my dear", "Personal - Romantic"),
        ("Miss you, can't wait to see you", "Personal - Romantic"),
        
        # Personal - Direct message
        ("Hey, what's up?", "Personal - Direct message number to number"),
        ("How are you doing?", "Personal - Direct message number to number"),
        ("Just checking in", "Personal - Direct message number to number"),
        
        # Promotional
        ("Special offer! 50% off on all items", "Promotional - All Promotional Messages"),
        ("New product launch - limited time deal", "Promotional - All Promotional Messages"),
        ("Free trial for premium membership", "Promotional - All Promotional Messages"),
        
        # Transactional - Financial
        ("Your payment of $100 has been processed", "Transactional - Financial"),
        ("Account balance: $1,250.50", "Transactional - Financial"),
        ("Transaction failed - insufficient funds", "Transactional - Financial"),
        
        # Transactional - OTP
        ("Your OTP is 123456", "Transactional - OTP"),
        ("Verification code: 789012", "Transactional - OTP"),
        ("Security code for login: 456789", "Transactional - OTP"),
        
        # Transactional - Healthcare
        ("Doctor appointment scheduled for next week", "Transactional - Health care related"),
        ("Lab test results are ready", "Transactional - Health care related"),
        ("Prescription refill reminder", "Transactional - Health care related"),
        
        # Edge cases
        ("Random text with no clear category", "Personal - Direct message number to number"),
        ("", "Unknown - Unknown"),
    ]
    
    df = pd.DataFrame(sample_data, columns=['sms', 'category'])
    return df


def main():
    """Main function to run the validation"""
    print("SMS Category Validation Script")
    print("=" * 50)
    
    # Initialize validator
    validator = SMSCategoryValidator()
    
    # Create sample data (replace with actual data loading)
    print("Loading sample data...")
    df = create_sample_data()
    print(f"Loaded {len(df)} SMS messages")
    
    # Run validation
    print("\nRunning validation...")
    results = validator.validate_categories(df)
    
    # Generate and display report
    print("\nGenerating report...")
    report = validator.generate_report(results)
    print(report)
    
    # Save detailed results to CSV
    detailed_df = pd.DataFrame(results['detailed_results'])
    detailed_df.to_csv('/workspace/validation_results.csv', index=False)
    print(f"\nDetailed results saved to validation_results.csv")
    
    # Save report to file
    with open('/workspace/validation_report.txt', 'w') as f:
        f.write(report)
    print("Report saved to validation_report.txt")


if __name__ == "__main__":
    main()
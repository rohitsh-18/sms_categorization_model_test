#!/usr/bin/env python3
"""
Advanced SMS Category Validation Script

This script provides more sophisticated validation approaches including:
- Machine Learning-based validation
- Statistical analysis
- Visualization capabilities
- Advanced accuracy metrics
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class AdvancedSMSCategoryValidator:
    """Advanced SMS Category Validation with ML approaches"""
    
    def __init__(self):
        self.categories = {
            'Personal': {
                'Meeting': [
                    'meeting', 'appointment', 'schedule', 'calendar', 'conference',
                    'call', 'discussion', 'briefing', 'session', 'interview',
                    'lunch', 'dinner', 'coffee', 'catch up', 'sync', 'agenda',
                    'conference room', 'zoom', 'teams', 'webinar'
                ],
                'Romantic': [
                    'love', 'honey', 'darling', 'sweetheart', 'baby', 'dear',
                    'miss you', 'kiss', 'hug', 'valentine', 'anniversary',
                    'date', 'romantic', 'heart', 'forever', 'together',
                    'beautiful', 'handsome', 'cute', 'adore', 'cherish'
                ],
                'Direct message number to number': [
                    'hey', 'hi', 'hello', 'whats up', 'how are you', 'how r u',
                    'text me', 'call me', 'message me', 'reply', 'answer',
                    'quick question', 'just checking', 'random', 'bored',
                    'sup', 'wassup', 'yo', 'whats going on', 'howdy'
                ]
            },
            'Promotional': {
                'All Promotional Messages': [
                    'offer', 'sale', 'discount', 'deal', 'promotion', 'special',
                    'limited time', 'exclusive', 'buy now', 'shop', 'store',
                    'advertisement', 'ad', 'marketing', 'campaign', 'launch',
                    'new product', 'upgrade', 'subscription', 'membership',
                    'free trial', 'bonus', 'cashback', 'reward', 'prize',
                    'coupon', 'voucher', 'bargain', 'clearance', 'flash sale'
                ]
            },
            'Transactional': {
                'Financial': [
                    'payment', 'transaction', 'bank', 'account', 'balance',
                    'deposit', 'withdrawal', 'transfer', 'credit', 'debit',
                    'invoice', 'bill', 'receipt', 'refund', 'charge',
                    'loan', 'mortgage', 'investment', 'stock', 'trading',
                    'salary', 'wage', 'income', 'expense', 'budget',
                    'atm', 'cash', 'money', 'dollar', 'rupee', 'currency'
                ],
                'OTP': [
                    'otp', 'verification code', 'pin', 'code', 'password',
                    'security code', 'authentication', 'verify', 'confirm',
                    'login', 'access', 'unlock', 'reset', 'activate',
                    'one time password', 'temporary code', 'auth code',
                    '2fa', 'two factor', 'sms code', 'verification'
                ],
                'Health care related': [
                    'doctor', 'hospital', 'clinic', 'medical', 'health',
                    'appointment', 'prescription', 'medicine', 'treatment',
                    'test results', 'lab', 'xray', 'scan', 'surgery',
                    'emergency', 'ambulance', 'nurse', 'patient', 'care',
                    'insurance', 'claim', 'coverage', 'benefits', 'pharmacy',
                    'diagnosis', 'symptoms', 'therapy', 'rehabilitation'
                ]
            }
        }
        
        self.models = {}
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for each category"""
        self.patterns = {}
        for level1, level2_dict in self.categories.items():
            self.patterns[level1] = {}
            for level2, keywords in level2_dict.items():
                pattern = '|'.join(re.escape(keyword) for keyword in keywords)
                self.patterns[level1][level2] = re.compile(pattern, re.IGNORECASE)
    
    def train_ml_models(self, df: pd.DataFrame, sms_col: str = 'sms', 
                       category_col: str = 'category') -> Dict:
        """Train machine learning models for validation"""
        print("Training ML models...")
        
        # Prepare data
        df['parsed_level1'] = df[category_col].apply(self._parse_level1_category)
        df['parsed_level2'] = df[category_col].apply(self._parse_level2_category)
        
        # Remove unknown categories
        df_clean = df[df['parsed_level1'] != 'Unknown'].copy()
        
        if len(df_clean) < 10:
            print("Warning: Not enough data for ML training")
            return {}
        
        # Train Level 1 model
        X = self.vectorizer.fit_transform(df_clean[sms_col])
        y_level1 = df_clean['parsed_level1']
        
        models = {
            'naive_bayes_l1': MultinomialNB(),
            'logistic_l1': LogisticRegression(max_iter=1000),
            'random_forest_l1': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        for name, model in models.items():
            try:
                model.fit(X, y_level1)
                self.models[name] = model
                print(f"Trained {name}")
            except Exception as e:
                print(f"Failed to train {name}: {e}")
        
        return self.models
    
    def predict_ml(self, sms_text: str) -> Tuple[str, str, float]:
        """Predict category using trained ML models"""
        if not self.models:
            return self.predict_keyword_based(sms_text)
        
        X = self.vectorizer.transform([sms_text])
        
        # Get predictions from all models
        predictions = []
        for name, model in self.models.items():
            if 'l1' in name:
                pred = model.predict(X)[0]
                prob = model.predict_proba(X).max()
                predictions.append((pred, prob))
        
        if not predictions:
            return self.predict_keyword_based(sms_text)
        
        # Use majority voting
        pred_counts = Counter([p[0] for p in predictions])
        most_common = pred_counts.most_common(1)[0][0]
        avg_confidence = np.mean([p[1] for p in predictions if p[0] == most_common])
        
        # For now, return level1 prediction and placeholder for level2
        return most_common, "Unknown", avg_confidence
    
    def predict_keyword_based(self, sms_text: str) -> Tuple[str, str, float]:
        """Predict category based on keyword matching"""
        best_match = None
        best_score = 0
        
        for level1, level2_dict in self.patterns.items():
            for level2, pattern in level2_dict.items():
                matches = pattern.findall(sms_text)
                if matches:
                    confidence = len(matches) / len(sms_text.split()) if sms_text.split() else 0
                    if confidence > best_score:
                        best_score = confidence
                        best_match = (level1, level2)
        
        if best_match:
            return best_match[0], best_match[1], best_score
        else:
            return "Unknown", "Unknown", 0.0
    
    def comprehensive_validation(self, df: pd.DataFrame, sms_col: str = 'sms', 
                               category_col: str = 'category') -> Dict:
        """Comprehensive validation with multiple approaches"""
        print("Running comprehensive validation...")
        
        results = {
            'total_sms': len(df),
            'keyword_results': {},
            'ml_results': {},
            'comparison': {},
            'statistical_analysis': {},
            'detailed_results': []
        }
        
        # Parse categories
        df['parsed_level1'] = df[category_col].apply(self._parse_level1_category)
        df['parsed_level2'] = df[category_col].apply(self._parse_level2_category)
        
        # Keyword-based validation
        print("Running keyword-based validation...")
        keyword_predictions = df[sms_col].apply(self.predict_keyword_based)
        df['kw_pred_l1'] = [p[0] for p in keyword_predictions]
        df['kw_pred_l2'] = [p[1] for p in keyword_predictions]
        df['kw_confidence'] = [p[2] for p in keyword_predictions]
        
        # ML-based validation
        print("Running ML-based validation...")
        ml_predictions = df[sms_col].apply(self.predict_ml)
        df['ml_pred_l1'] = [p[0] for p in ml_predictions]
        df['ml_pred_l2'] = [p[1] for p in ml_predictions]
        df['ml_confidence'] = [p[2] for p in ml_predictions]
        
        # Calculate accuracies
        results['keyword_results'] = {
            'level1_accuracy': (df['parsed_level1'] == df['kw_pred_l1']).mean(),
            'level2_accuracy': (df['parsed_level2'] == df['kw_pred_l2']).mean(),
            'overall_accuracy': ((df['parsed_level1'] == df['kw_pred_l1']) & 
                               (df['parsed_level2'] == df['kw_pred_l2'])).mean()
        }
        
        results['ml_results'] = {
            'level1_accuracy': (df['parsed_level1'] == df['ml_pred_l1']).mean(),
            'level2_accuracy': (df['parsed_level2'] == df['ml_pred_l2']).mean(),
            'overall_accuracy': ((df['parsed_level1'] == df['ml_pred_l1']) & 
                               (df['parsed_level2'] == df['ml_pred_l2'])).mean()
        }
        
        # Comparison analysis
        results['comparison'] = {
            'agreement_rate': (df['kw_pred_l1'] == df['ml_pred_l1']).mean(),
            'keyword_better': ((df['parsed_level1'] == df['kw_pred_l1']) & 
                             (df['parsed_level1'] != df['ml_pred_l1'])).sum(),
            'ml_better': ((df['parsed_level1'] == df['ml_pred_l1']) & 
                         (df['parsed_level1'] != df['kw_pred_l1'])).sum()
        }
        
        # Statistical analysis
        results['statistical_analysis'] = {
            'avg_confidence_keyword': df['kw_confidence'].mean(),
            'avg_confidence_ml': df['ml_confidence'].mean(),
            'high_confidence_incorrect_kw': ((df['kw_confidence'] > 0.5) & 
                                           (df['parsed_level1'] != df['kw_pred_l1'])).sum(),
            'high_confidence_incorrect_ml': ((df['ml_confidence'] > 0.5) & 
                                           (df['parsed_level1'] != df['ml_pred_l1'])).sum()
        }
        
        # Detailed results
        for idx, row in df.iterrows():
            result = {
                'sms_id': idx,
                'sms_text': row[sms_col][:100] + '...' if len(row[sms_col]) > 100 else row[sms_col],
                'true_level1': row['parsed_level1'],
                'true_level2': row['parsed_level2'],
                'kw_pred_l1': row['kw_pred_l1'],
                'kw_pred_l2': row['kw_pred_l2'],
                'kw_confidence': row['kw_confidence'],
                'ml_pred_l1': row['ml_pred_l1'],
                'ml_pred_l2': row['ml_pred_l2'],
                'ml_confidence': row['ml_confidence'],
                'kw_correct': row['parsed_level1'] == row['kw_pred_l1'],
                'ml_correct': row['parsed_level1'] == row['ml_pred_l1'],
                'methods_agree': row['kw_pred_l1'] == row['ml_pred_l1']
            }
            results['detailed_results'].append(result)
        
        return results
    
    def _parse_level1_category(self, category_str: str) -> str:
        """Parse level 1 category from category string"""
        if pd.isna(category_str):
            return "Unknown"
        
        category_str = str(category_str).strip().lower()
        
        if 'personal' in category_str:
            return 'Personal'
        elif 'promotional' in category_str:
            return 'Promotional'
        elif 'transactional' in category_str:
            return 'Transactional'
        else:
            return 'Unknown'
    
    def _parse_level2_category(self, category_str: str) -> str:
        """Parse level 2 category from category string"""
        if pd.isna(category_str):
            return "Unknown"
        
        category_str = str(category_str).strip().lower()
        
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
    
    def generate_advanced_report(self, results: Dict, save_path: Optional[str] = None) -> str:
        """Generate advanced validation report"""
        report = []
        report.append("=" * 100)
        report.append("ADVANCED SMS CATEGORY VALIDATION REPORT")
        report.append("=" * 100)
        report.append("")
        
        # Overall statistics
        report.append("OVERALL STATISTICS:")
        report.append(f"Total SMS messages: {results['total_sms']}")
        report.append("")
        
        # Keyword-based results
        report.append("KEYWORD-BASED VALIDATION:")
        kw_results = results['keyword_results']
        report.append(f"Level 1 Accuracy: {kw_results['level1_accuracy']:.2%}")
        report.append(f"Level 2 Accuracy: {kw_results['level2_accuracy']:.2%}")
        report.append(f"Overall Accuracy: {kw_results['overall_accuracy']:.2%}")
        report.append("")
        
        # ML-based results
        report.append("MACHINE LEARNING VALIDATION:")
        ml_results = results['ml_results']
        report.append(f"Level 1 Accuracy: {ml_results['level1_accuracy']:.2%}")
        report.append(f"Level 2 Accuracy: {ml_results['level2_accuracy']:.2%}")
        report.append(f"Overall Accuracy: {ml_results['overall_accuracy']:.2%}")
        report.append("")
        
        # Comparison
        report.append("METHOD COMPARISON:")
        comp = results['comparison']
        report.append(f"Agreement Rate: {comp['agreement_rate']:.2%}")
        report.append(f"Keyword Better: {comp['keyword_better']} cases")
        report.append(f"ML Better: {comp['ml_better']} cases")
        report.append("")
        
        # Statistical analysis
        report.append("STATISTICAL ANALYSIS:")
        stats = results['statistical_analysis']
        report.append(f"Average Keyword Confidence: {stats['avg_confidence_keyword']:.3f}")
        report.append(f"Average ML Confidence: {stats['avg_confidence_ml']:.3f}")
        report.append(f"High Confidence Incorrect (Keyword): {stats['high_confidence_incorrect_kw']}")
        report.append(f"High Confidence Incorrect (ML): {stats['high_confidence_incorrect_ml']}")
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS:")
        if kw_results['overall_accuracy'] > ml_results['overall_accuracy']:
            report.append("- Keyword-based approach performs better for this dataset")
        else:
            report.append("- Machine learning approach performs better for this dataset")
        
        if comp['agreement_rate'] < 0.7:
            report.append("- Low agreement between methods suggests need for more training data")
        
        if stats['high_confidence_incorrect_kw'] > 0:
            report.append("- High confidence incorrect predictions indicate potential keyword issues")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Advanced report saved to {save_path}")
        
        return report_text
    
    def create_visualizations(self, results: Dict, save_dir: str = "/workspace"):
        """Create visualization plots"""
        try:
            # Set up the plotting style
            plt.style.use('seaborn-v0_8')
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('SMS Category Validation Analysis', fontsize=16)
            
            # 1. Accuracy comparison
            methods = ['Keyword-based', 'Machine Learning']
            accuracies = [
                results['keyword_results']['overall_accuracy'],
                results['ml_results']['overall_accuracy']
            ]
            
            axes[0, 0].bar(methods, accuracies, color=['skyblue', 'lightcoral'])
            axes[0, 0].set_title('Overall Accuracy Comparison')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].set_ylim(0, 1)
            
            # Add value labels on bars
            for i, v in enumerate(accuracies):
                axes[0, 0].text(i, v + 0.01, f'{v:.2%}', ha='center')
            
            # 2. Confidence distribution
            detailed_df = pd.DataFrame(results['detailed_results'])
            axes[0, 1].hist(detailed_df['kw_confidence'], bins=20, alpha=0.7, 
                           label='Keyword', color='skyblue')
            axes[0, 1].hist(detailed_df['ml_confidence'], bins=20, alpha=0.7, 
                           label='ML', color='lightcoral')
            axes[0, 1].set_title('Confidence Score Distribution')
            axes[0, 1].set_xlabel('Confidence Score')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].legend()
            
            # 3. Method agreement
            agreement_data = [results['comparison']['agreement_rate'], 
                            1 - results['comparison']['agreement_rate']]
            axes[1, 0].pie(agreement_data, labels=['Agree', 'Disagree'], 
                          autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
            axes[1, 0].set_title('Method Agreement Rate')
            
            # 4. Performance by category (if available)
            # This would need category-wise breakdown
            axes[1, 1].text(0.5, 0.5, 'Category Performance\n(Requires category breakdown)', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Performance by Category')
            
            plt.tight_layout()
            plt.savefig(f'{save_dir}/validation_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Visualizations saved to {save_dir}/validation_analysis.png")
            
        except Exception as e:
            print(f"Warning: Could not create visualizations: {e}")


def create_sample_data() -> pd.DataFrame:
    """Create sample data for testing"""
    sample_data = [
        # Personal - Meeting
        ("Hey, can we schedule a meeting for tomorrow at 2 PM?", "Personal - Meeting"),
        ("Let's have a coffee discussion about the project", "Personal - Meeting"),
        ("Conference call at 3 PM today", "Personal - Meeting"),
        ("Zoom meeting link sent", "Personal - Meeting"),
        
        # Personal - Romantic
        ("I love you so much, honey", "Personal - Romantic"),
        ("Happy anniversary, my dear", "Personal - Romantic"),
        ("Miss you, can't wait to see you", "Personal - Romantic"),
        ("You look beautiful today", "Personal - Romantic"),
        
        # Personal - Direct message
        ("Hey, what's up?", "Personal - Direct message number to number"),
        ("How are you doing?", "Personal - Direct message number to number"),
        ("Just checking in", "Personal - Direct message number to number"),
        ("Yo, wassup?", "Personal - Direct message number to number"),
        
        # Promotional
        ("Special offer! 50% off on all items", "Promotional - All Promotional Messages"),
        ("New product launch - limited time deal", "Promotional - All Promotional Messages"),
        ("Free trial for premium membership", "Promotional - All Promotional Messages"),
        ("Flash sale - 24 hours only!", "Promotional - All Promotional Messages"),
        
        # Transactional - Financial
        ("Your payment of $100 has been processed", "Transactional - Financial"),
        ("Account balance: $1,250.50", "Transactional - Financial"),
        ("Transaction failed - insufficient funds", "Transactional - Financial"),
        ("ATM withdrawal of $50", "Transactional - Financial"),
        
        # Transactional - OTP
        ("Your OTP is 123456", "Transactional - OTP"),
        ("Verification code: 789012", "Transactional - OTP"),
        ("Security code for login: 456789", "Transactional - OTP"),
        ("2FA code: 987654", "Transactional - OTP"),
        
        # Transactional - Healthcare
        ("Doctor appointment scheduled for next week", "Transactional - Health care related"),
        ("Lab test results are ready", "Transactional - Health care related"),
        ("Prescription refill reminder", "Transactional - Health care related"),
        ("Insurance claim approved", "Transactional - Health care related"),
        
        # Edge cases
        ("Random text with no clear category", "Personal - Direct message number to number"),
        ("", "Unknown - Unknown"),
    ]
    
    df = pd.DataFrame(sample_data, columns=['sms', 'category'])
    return df


def main():
    """Main function to run advanced validation"""
    print("Advanced SMS Category Validation Script")
    print("=" * 60)
    
    # Initialize validator
    validator = AdvancedSMSCategoryValidator()
    
    # Create sample data
    print("Loading sample data...")
    df = create_sample_data()
    print(f"Loaded {len(df)} SMS messages")
    
    # Train ML models
    validator.train_ml_models(df)
    
    # Run comprehensive validation
    print("\nRunning comprehensive validation...")
    results = validator.comprehensive_validation(df)
    
    # Generate advanced report
    print("\nGenerating advanced report...")
    report = validator.generate_advanced_report(results)
    print(report)
    
    # Create visualizations
    print("\nCreating visualizations...")
    validator.create_visualizations(results)
    
    # Save detailed results
    detailed_df = pd.DataFrame(results['detailed_results'])
    detailed_df.to_csv('/workspace/advanced_validation_results.csv', index=False)
    print(f"\nDetailed results saved to advanced_validation_results.csv")
    
    # Save advanced report
    with open('/workspace/advanced_validation_report.txt', 'w') as f:
        f.write(report)
    print("Advanced report saved to advanced_validation_report.txt")


if __name__ == "__main__":
    main()
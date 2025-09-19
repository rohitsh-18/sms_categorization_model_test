# SMS Category Validation Script

This Python script validates SMS category assignments by comparing predicted categories with expected categories based on SMS content analysis. It provides multiple validation approaches including keyword-based matching and comprehensive accuracy metrics.

## Categories Supported

### Level 1 - Personal
- **Level 2 - Meeting**: Meeting, appointment, schedule, conference, call, discussion, etc.
- **Level 2 - Romantic**: Love, honey, darling, anniversary, date, romantic, etc.
- **Level 2 - Direct message number to number**: Hey, hi, hello, casual conversation, etc.

### Level 1 - Promotional
- **Level 2 - All Promotional Messages**: Offers, sales, discounts, advertisements, marketing, etc.

### Level 1 - Transactional
- **Level 2 - Financial**: Payment, transaction, bank, account, balance, invoice, etc.
- **Level 2 - OTP**: OTP, verification code, PIN, security code, authentication, etc.
- **Level 2 - Health care related**: Doctor, hospital, medical, appointment, prescription, etc.

## Features

- **Keyword-based Validation**: Uses comprehensive keyword matching for each category
- **Multiple Accuracy Metrics**: Level 1, Level 2, and overall accuracy calculations
- **Confusion Matrix**: Visual representation of classification performance
- **Detailed Reporting**: Comprehensive validation report with incorrect predictions
- **Category-wise Analysis**: Individual accuracy for each category
- **Confidence Scoring**: Confidence levels for predictions
- **CSV Export**: Detailed results exported to CSV for further analysis

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from sms_category_validator import SMSCategoryValidator
import pandas as pd

# Load your data
df = pd.read_csv('your_sms_data.csv')  # Should have 'sms' and 'category' columns

# Initialize validator
validator = SMSCategoryValidator()

# Run validation
results = validator.validate_categories(df, sms_col='sms', category_col='category')

# Generate report
report = validator.generate_report(results, save_path='validation_report.txt')
print(report)
```

### Running the Script

```bash
python sms_category_validator.py
```

This will run the script with sample data and generate:
- `validation_report.txt`: Detailed validation report
- `validation_results.csv`: Detailed results for each SMS

## Input Data Format

Your CSV file should have at least two columns:
- `sms`: The SMS text content
- `category`: The assigned category (e.g., "Personal - Meeting", "Transactional - OTP")

Example:
```csv
sms,category
"Hey, can we schedule a meeting?",Personal - Meeting
"Your OTP is 123456",Transactional - OTP
"Special offer! 50% off",Promotional - All Promotional Messages
```

## Validation Approaches

### 1. Keyword-based Validation
- Uses comprehensive keyword lists for each category
- Case-insensitive matching
- Confidence scoring based on keyword density

### 2. Accuracy Metrics
- **Level 1 Accuracy**: Accuracy for main categories (Personal, Promotional, Transactional)
- **Level 2 Accuracy**: Accuracy for sub-categories (Meeting, OTP, etc.)
- **Overall Accuracy**: Combined accuracy score

### 3. Detailed Analysis
- Incorrect predictions with reasons
- High confidence incorrect predictions (potential model issues)
- Category-wise performance breakdown

## Output Files

1. **validation_report.txt**: Human-readable validation report
2. **validation_results.csv**: Detailed results for each SMS with predictions and accuracy

## Customization

### Adding New Categories
Edit the `categories` dictionary in the `SMSCategoryValidator` class:

```python
self.categories = {
    'NewLevel1': {
        'NewLevel2': ['keyword1', 'keyword2', 'keyword3']
    }
}
```

### Modifying Keywords
Update the keyword lists in the `categories` dictionary to improve accuracy for your specific use case.

## Model Accuracy Assessment

This script helps assess AI model accuracy by:

1. **Ground Truth Comparison**: Comparing AI predictions with keyword-based validation
2. **Confidence Analysis**: Identifying high-confidence incorrect predictions
3. **Category Performance**: Understanding which categories the model struggles with
4. **Error Pattern Analysis**: Finding common misclassification patterns

## Example Output

```
SMS CATEGORY VALIDATION REPORT
================================================================================

OVERALL STATISTICS:
Total SMS messages: 20
Level 1 Accuracy: 85.00%
Level 2 Accuracy: 80.00%
Overall Accuracy: 82.50%

CATEGORY-WISE ACCURACY:
Personal: 90.00%
Promotional: 100.00%
Transactional: 75.00%
```

## Troubleshooting

1. **Low Accuracy**: Check if your category keywords need updating
2. **Missing Categories**: Ensure your data includes all expected category formats
3. **Encoding Issues**: Make sure your CSV file is UTF-8 encoded

## Contributing

Feel free to extend this script by:
- Adding more sophisticated NLP techniques
- Implementing machine learning-based validation
- Adding support for more languages
- Improving keyword lists based on your data
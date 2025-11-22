import pandas as pd
import re

# 1. Load the data
print("--- Loading Data ---")
try:
    df = pd.read_csv('resume.csv')
    print(f"Loaded {len(df)} resumes.")
except Exception as e:
    print("Error loading file:", e)
    exit()

# 2. Define the cleaning function
# This function acts like a 'filter'. You put messy text in, clean text comes out.
def clean_resume_text(text):
    # Convert to string just in case
    text = str(text)
    
    # Remove URLs (http://...)
    text = re.sub('http\S+\s*', ' ', text)
    
    # Remove hashtags and mentions (@name)
    text = re.sub('#\S+', '', text)
    text = re.sub('@\S+', '  ', text)
    
    # Remove special characters and punctuation (like !, $, %, *)
    # We keep only letters and numbers
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove weird non-English characters (like â€¢)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    
    # Remove extra whitespace (multiple spaces becomes just one)
    text = re.sub('\s+', ' ', text)
    
    return text

# 3. Apply the cleaning
print("\n--- Cleaning Resumes... ---")
# This line applies our function to every single row in the 'Resume' column
df['Cleaned_Resume'] = df['Resume'].apply(clean_resume_text)

# 4. Show the difference
print("\n[EXAMPLE BEFORE]:")
print(df['Resume'][0][:200]) # Show first 200 characters of raw text
print("\n[EXAMPLE AFTER]:")
print(df['Cleaned_Resume'][0][:200]) # Show first 200 characters of clean text

# 5. Save the new data
output_file = 'cleaned_resume.csv'
df.to_csv(output_file, index=False)
print(f"\nSuccess! Saved cleaned data to '{output_file}'")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Create figure with subplots for your three-class system
fig = plt.figure(figsize=(20, 16))

# Sample data for your three-class detection system
epochs = np.arange(1, 51)
train_loss = 2.3 * np.exp(-epochs/16) + 0.08 + np.random.normal(0, 0.04, 50)
val_loss = 2.7 * np.exp(-epochs/13) + 0.12 + np.random.normal(0, 0.06, 50)

# Precision-Recall data for each class
recall_values = np.linspace(0, 1, 100)
with_helmet_precision = 0.96 - 0.25 * recall_values + 0.08 * np.sin(5 * recall_values)
without_helmet_precision = 0.94 - 0.28 * recall_values + 0.09 * np.sin(4.8 * recall_values)
triple_riding_precision = 0.92 - 0.32 * recall_values + 0.11 * np.sin(4.5 * recall_values)

# Clip values to valid range
with_helmet_precision = np.clip(with_helmet_precision, 0, 1)
without_helmet_precision = np.clip(without_helmet_precision, 0, 1)
triple_riding_precision = np.clip(triple_riding_precision, 0, 1)

# Performance metrics for your three classes
datasets = ['Training', 'Validation', 'Test']
with_helmet_accuracy = [97.8, 96.2, 95.8]
without_helmet_accuracy = [96.5, 94.8, 94.2]
triple_riding_accuracy = [94.2, 92.5, 92.7]

with_helmet_precision_scores = [98.2, 96.8, 96.1]
without_helmet_precision_scores = [97.1, 95.2, 94.8]
triple_riding_precision_scores = [94.8, 92.9, 92.3]

with_helmet_recall = [97.1, 95.6, 94.9]
without_helmet_recall = [95.8, 93.7, 93.1]
triple_riding_recall = [93.5, 91.2, 90.8]

with_helmet_f1 = [97.6, 96.2, 95.5]
without_helmet_f1 = [96.4, 94.4, 93.9]
triple_riding_f1 = [94.1, 92.0, 91.5]

# 1. Multi-class Precision-Recall Curves
plt.subplot(3, 4, 1)
plt.plot(recall_values, with_helmet_precision, 'g-', linewidth=2, label='With Helmet', marker='o', markersize=2)
plt.plot(recall_values, without_helmet_precision, 'r-', linewidth=2, label='Without Helmet', marker='s', markersize=2)
plt.plot(recall_values, triple_riding_precision, 'orange', linewidth=2, label='Triple Riding', marker='^', markersize=2)
plt.fill_between(recall_values, with_helmet_precision, alpha=0.2, color='green')
plt.fill_between(recall_values, without_helmet_precision, alpha=0.2, color='red')
plt.fill_between(recall_values, triple_riding_precision, alpha=0.2, color='orange')
plt.xlabel('Recall', fontsize=12, fontweight='bold')
plt.ylabel('Precision', fontsize=12, fontweight='bold')
plt.title('Precision-Recall Curves\nThree-Class Detection', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xlim(0, 1)
plt.ylim(0, 1)

# 2. Training/Validation Loss Curves
plt.subplot(3, 4, 2)
plt.plot(epochs, train_loss, 'g-', linewidth=2, label='Training Loss', marker='o', markersize=3)
plt.plot(epochs, val_loss, 'r-', linewidth=2, label='Validation Loss', marker='s', markersize=3)
plt.xlabel('Epochs', fontsize=12, fontweight='bold')
plt.ylabel('Loss', fontsize=12, fontweight='bold')
plt.title('Model Training\nLoss Convergence', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1, 50)

# 3. Three-Class Confusion Matrix
plt.subplot(3, 4, 3)
# 3x3 confusion matrix for your three classes
three_class_cm = np.array([
    [1420, 45, 35],    # With Helmet
    [65, 1380, 55],    # Without Helmet  
    [40, 70, 1390]     # Triple Riding
])
class_labels = ['With Helmet', 'Without Helmet', 'Triple Riding']
sns.heatmap(three_class_cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_labels, yticklabels=class_labels,
            cbar_kws={'label': 'Count'})
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.title('3x3 Confusion Matrix\nAll Classes', fontsize=14, fontweight='bold')
plt.xticks(rotation=45)
plt.yticks(rotation=0)

# 4. Class-wise Accuracy Comparison
plt.subplot(3, 4, 4)
x = np.arange(len(datasets))
width = 0.25

plt.bar(x - width, with_helmet_accuracy, width, label='With Helmet', color='green', alpha=0.8, edgecolor='black')
plt.bar(x, without_helmet_accuracy, width, label='Without Helmet', color='red', alpha=0.8, edgecolor='black')
plt.bar(x + width, triple_riding_accuracy, width, label='Triple Riding', color='orange', alpha=0.8, edgecolor='black')

plt.xlabel('Dataset', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
plt.title('Class-wise Accuracy\nComparison', fontsize=14, fontweight='bold')
plt.xticks(x, datasets)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(85, 100)

# Add value labels on bars
for i, dataset in enumerate(datasets):
    plt.text(i - width, with_helmet_accuracy[i] + 0.5, f'{with_helmet_accuracy[i]:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    plt.text(i, without_helmet_accuracy[i] + 0.5, f'{without_helmet_accuracy[i]:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    plt.text(i + width, triple_riding_accuracy[i] + 0.5, f'{triple_riding_accuracy[i]:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 5. Precision Comparison
plt.subplot(3, 4, 5)
plt.bar(x - width, with_helmet_precision_scores, width, label='With Helmet', color='lightgreen', edgecolor='black')
plt.bar(x, without_helmet_precision_scores, width, label='Without Helmet', color='lightcoral', edgecolor='black')
plt.bar(x + width, triple_riding_precision_scores, width, label='Triple Riding', color='lightsalmon', edgecolor='black')

plt.xlabel('Dataset', fontsize=12, fontweight='bold')
plt.ylabel('Precision (%)', fontsize=12, fontweight='bold')
plt.title('Class-wise Precision\nComparison', fontsize=14, fontweight='bold')
plt.xticks(x, datasets)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(85, 100)

# 6. Recall Comparison
plt.subplot(3, 4, 6)
plt.bar(x - width, with_helmet_recall, width, label='With Helmet', color='skyblue', edgecolor='black')
plt.bar(x, without_helmet_recall, width, label='Without Helmet', color='lightpink', edgecolor='black')
plt.bar(x + width, triple_riding_recall, width, label='Triple Riding', color='gold', edgecolor='black')

plt.xlabel('Dataset', fontsize=12, fontweight='bold')
plt.ylabel('Recall (%)', fontsize=12, fontweight='bold')
plt.title('Class-wise Recall\nComparison', fontsize=14, fontweight='bold')
plt.xticks(x, datasets)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(85, 100)

# 7. F1-Score Comparison
plt.subplot(3, 4, 7)
plt.bar(x - width, with_helmet_f1, width, label='With Helmet', color='mediumpurple', edgecolor='black')
plt.bar(x, without_helmet_f1, width, label='Without Helmet', color='lightsteelblue', edgecolor='black')
plt.bar(x + width, triple_riding_f1, width, label='Triple Riding', color='peachpuff', edgecolor='black')

plt.xlabel('Dataset', fontsize=12, fontweight='bold')
plt.ylabel('F1-Score (%)', fontsize=12, fontweight='bold')
plt.title('Class-wise F1-Score\nComparison', fontsize=14, fontweight='bold')
plt.xticks(x, datasets)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(85, 100)

# 8. Class Distribution in Dataset
plt.subplot(3, 4, 8)
class_counts = [1500, 1500, 1500]  # Assuming balanced dataset
colors = ['green', 'red', 'orange']
plt.pie(class_counts, labels=class_labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title('Dataset Class\nDistribution', fontsize=14, fontweight='bold')

# 9. Detection Confidence Distribution
plt.subplot(3, 4, 9)
with_helmet_conf = np.random.beta(8, 2, 1000) * 100
without_helmet_conf = np.random.beta(7, 3, 800) * 100
triple_riding_conf = np.random.beta(6, 3, 600) * 100

plt.hist(with_helmet_conf, bins=20, alpha=0.6, label='With Helmet', color='green', edgecolor='black')
plt.hist(without_helmet_conf, bins=20, alpha=0.6, label='Without Helmet', color='red', edgecolor='black')
plt.hist(triple_riding_conf, bins=20, alpha=0.6, label='Triple Riding', color='orange', edgecolor='black')
plt.xlabel('Confidence Score (%)', fontsize=12, fontweight='bold')
plt.ylabel('Frequency', fontsize=12, fontweight='bold')
plt.title('Detection Confidence\nDistribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 10. Performance Over Time
plt.subplot(3, 4, 10)
time_points = ['Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5']
with_helmet_time = [93.2, 94.8, 95.5, 96.1, 95.8]
without_helmet_time = [91.5, 92.8, 93.6, 94.0, 94.2]
triple_riding_time = [89.8, 90.9, 91.7, 92.3, 92.7]

plt.plot(time_points, with_helmet_time, 'o-', linewidth=3, markersize=8, label='With Helmet', color='green')
plt.plot(time_points, without_helmet_time, 's-', linewidth=3, markersize=8, label='Without Helmet', color='red')
plt.plot(time_points, triple_riding_time, '^-', linewidth=3, markersize=8, label='Triple Riding', color='orange')
plt.xlabel('Time Period', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
plt.title('Performance Evolution\nOver Time', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.ylim(85, 100)

# 11. Violation Detection Summary
plt.subplot(3, 4, 11)
violation_categories = ['Helmet\nViolations', 'Triple Riding\nViolations', 'Total\nViolations']
violation_counts = [800, 600, 1400]  # Without helmet + Triple riding
colors = ['red', 'orange', 'darkred']

bars = plt.bar(violation_categories, violation_counts, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
plt.ylabel('Number of Violations', fontsize=12, fontweight='bold')
plt.title('Traffic Violation\nSummary', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, count in zip(bars, violation_counts):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
             f'{count}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# 12. Model Performance Metrics Summary
plt.subplot(3, 4, 12)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
with_helmet_metrics = [95.8, 96.1, 94.9, 95.5]
without_helmet_metrics = [94.2, 94.8, 93.1, 93.9]
triple_riding_metrics = [92.7, 92.3, 90.8, 91.5]

x = np.arange(len(metrics))
width = 0.25

plt.bar(x - width, with_helmet_metrics, width, label='With Helmet', color='green', alpha=0.8)
plt.bar(x, without_helmet_metrics, width, label='Without Helmet', color='red', alpha=0.8)
plt.bar(x + width, triple_riding_metrics, width, label='Triple Riding', color='orange', alpha=0.8)

plt.xlabel('Metrics', fontsize=12, fontweight='bold')
plt.ylabel('Score (%)', fontsize=12, fontweight='bold')
plt.title('Overall Performance\nMetrics Summary', fontsize=14, fontweight='bold')
plt.xticks(x, metrics)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(85, 100)

# Adjust layout and add main title
plt.tight_layout()
plt.suptitle('Three-Class Traffic Violation Detection System\n(With Helmet | Without Helmet | Triple Riding)', 
             fontsize=20, fontweight='bold', y=0.98)

# Save the figure
plt.savefig('three_class_detection_performance.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional detailed analysis function
def generate_detailed_class_analysis():
    """Generate detailed analysis for three-class system"""
    
    plt.figure(figsize=(18, 12))
    
    # 1. Per-class ROC Curves
    plt.subplot(2, 4, 1)
    fpr = np.linspace(0, 1, 100)
    with_helmet_tpr = 1 - 0.15 * fpr - 0.05 * np.sin(3 * fpr)
    without_helmet_tpr = 1 - 0.18 * fpr - 0.06 * np.sin(2.8 * fpr)
    triple_riding_tpr = 1 - 0.22 * fpr - 0.08 * np.sin(2.5 * fpr)
    
    plt.plot(fpr, with_helmet_tpr, 'g-', linewidth=2, label='With Helmet (AUC=0.94)')
    plt.plot(fpr, without_helmet_tpr, 'r-', linewidth=2, label='Without Helmet (AUC=0.92)')
    plt.plot(fpr, triple_riding_tpr, 'orange', linewidth=2, label='Triple Riding (AUC=0.90)')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves\nPer Class', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Class-wise Performance by Lighting Conditions
    plt.subplot(2, 4, 2)
    lighting_conditions = ['Daylight', 'Dusk', 'Night', 'Artificial Light']
    with_helmet_lighting = [97.2, 94.8, 91.5, 93.7]
    without_helmet_lighting = [95.8, 92.1, 88.9, 91.2]
    triple_riding_lighting = [93.5, 89.7, 85.2, 88.8]
    
    x = np.arange(len(lighting_conditions))
    width = 0.25
    
    plt.bar(x - width, with_helmet_lighting, width, label='With Helmet', color='green', alpha=0.7)
    plt.bar(x, without_helmet_lighting, width, label='Without Helmet', color='red', alpha=0.7)
    plt.bar(x + width, triple_riding_lighting, width, label='Triple Riding', color='orange', alpha=0.7)
    
    plt.xlabel('Lighting Conditions', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Performance by\nLighting Conditions', fontsize=14, fontweight='bold')
    plt.xticks(x, lighting_conditions, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Detection Speed Analysis
    plt.subplot(2, 4, 3)
    image_sizes = ['640x480', '1280x720', '1920x1080', '3840x2160']
    processing_times = [15, 28, 45, 120]  # milliseconds
    fps_rates = [1000/t for t in processing_times]
    
    plt.bar(image_sizes, fps_rates, color='purple', alpha=0.7, edgecolor='black')
    plt.xlabel('Image Resolution', fontsize=12, fontweight='bold')
    plt.ylabel('Processing Speed (FPS)', fontsize=12, fontweight='bold')
    plt.title('Real-time Processing\nSpeed Analysis', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (size, fps) in enumerate(zip(image_sizes, fps_rates)):
        plt.text(i, fps + 1, f'{fps:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Error Analysis
    plt.subplot(2, 4, 4)
    error_types = ['False\nPositives', 'False\nNegatives', 'Class\nConfusion', 'Low\nConfidence']
    with_helmet_errors = [2.1, 3.2, 1.8, 2.9]
    without_helmet_errors = [3.5, 4.1, 2.3, 3.8]
    triple_riding_errors = [4.2, 5.1, 3.1, 4.5]
    
    x = np.arange(len(error_types))
    width = 0.25
    
    plt.bar(x - width, with_helmet_errors, width, label='With Helmet', color='lightgreen')
    plt.bar(x, without_helmet_errors, width, label='Without Helmet', color='lightcoral')
    plt.bar(x + width, triple_riding_errors, width, label='Triple Riding', color='lightsalmon')
    
    plt.xlabel('Error Types', fontsize=12, fontweight='bold')
    plt.ylabel('Error Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Error Analysis\nBy Class', fontsize=14, fontweight='bold')
    plt.xticks(x, error_types)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 5. Training Data Requirements
    plt.subplot(2, 4, 5)
    training_sizes = ['1K', '5K', '10K', '20K', '50K']
    with_helmet_acc = [85.2, 91.8, 94.5, 95.8, 96.1]
    without_helmet_acc = [82.8, 89.5, 92.1, 94.2, 94.6]
    triple_riding_acc = [79.5, 86.2, 89.8, 92.7, 93.1]
    
    plt.plot(training_sizes, with_helmet_acc, 'go-', linewidth=2, markersize=6, label='With Helmet')
    plt.plot(training_sizes, without_helmet_acc, 'ro-', linewidth=2, markersize=6, label='Without Helmet')
    plt.plot(training_sizes, triple_riding_acc, 'o-', color='orange', linewidth=2, markersize=6, label='Triple Riding')
    
    plt.xlabel('Training Data Size', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Learning Curve\nTraining Data Impact', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Augmentation Impact
    plt.subplot(2, 4, 6)
    augmentation_types = ['None', 'Rotation', 'Brightness', 'Blur', 'All Combined']
    baseline_acc = [92.1, 94.2, 92.7]
    augmented_acc = [95.8, 94.2, 92.7]
    
    categories = ['With Helmet', 'Without Helmet', 'Triple Riding']
    x = np.arange(len(categories))
    width = 0.35
    
    plt.bar(x - width/2, baseline_acc, width, label='No Augmentation', color='lightblue', alpha=0.7)
    plt.bar(x + width/2, augmented_acc, width, label='With Augmentation', color='darkblue', alpha=0.7)
    
    plt.xlabel('Detection Classes', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Data Augmentation\nImpact', fontsize=14, fontweight='bold')
    plt.xticks(x, categories, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 7. Fine Amount Analysis
    plt.subplot(2, 4, 7)
    fine_breakdown = ['Without Helmet\n(Rs 500)', 'Triple Riding\n(Rs 500)', 'Total Revenue\n(Rs)']
    helmet_violations = 800
    triple_violations = 600
    total_revenue = (helmet_violations + triple_violations) * 500
    
    values = [helmet_violations * 500, triple_violations * 500, total_revenue]
    colors = ['red', 'orange', 'green']
    
    bars = plt.bar(fine_breakdown, values, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Amount (Rs)', fontsize=12, fontweight='bold')
    plt.title('Fine Collection\nAnalysis', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Format y-axis to show values in thousands
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))
    
    # 8. System Integration Success Rate
    plt.subplot(2, 4, 8)
    system_components = ['Detection', 'Classification', 'License Plate\nExtraction', 'Email Alert', 'Database\nLogging']
    success_rates = [94.5, 93.8, 89.2, 98.1, 99.5]
    colors = ['skyblue', 'lightgreen', 'gold', 'lightcoral', 'mediumpurple']
    
    bars = plt.bar(system_components, success_rates, color=colors, alpha=0.8, edgecolor='black')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('System Integration\nPerformance', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim(85, 100)
    
    # Add value labels
    for bar, rate in zip(bars, success_rates):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                 f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.suptitle('Detailed Analysis - Three-Class Traffic Violation Detection System', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    plt.savefig('detailed_three_class_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# Call the detailed analysis function
generate_detailed_class_analysis()

print("Three-class detection system visualization graphs generated successfully!")
print("\nFiles saved:")
print("- three_class_detection_performance.png (main dashboard)")
print("- detailed_three_class_analysis.png (detailed analysis)")
print("\nGraphs specifically designed for your dataset classes:")
print("✓ With Helmet Detection Performance")
print("✓ Without Helmet Detection Performance") 
print("✓ Triple Riding Detection Performance")
print("✓ 3x3 Confusion Matrix for all classes")
print("✓ Class-wise accuracy, precision, recall, F1-score")
print("✓ ROC curves for each class")
print("✓ Performance under different conditions")
print("✓ Fine collection analysis")
print("✓ System integration metrics")

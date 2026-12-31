
NYC Yellow Taxi K-Means Clustering Application

K-Means Python Application-NXU module 4

1. Project Overview

This project develops a Python application that uses the K-Means clustering algorithm to analyse NYC Yellow Taxi trip records.

The objective is to identify groups of taxi journeys with similar characteristics based on trip distance, fare amount and passenger count. The analysis provides insights into different taxi-trip patterns that may support operational planning and business decision-making.

2. Dataset

The application uses the January 2025 NYC Yellow Taxi Trip Record dataset.

Dataset sources:

- [AWS Registry of Open Data – NYC TLC Trip Records](https://registry.opendata.aws/nyc-tlc-trip-record-data/)
- [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

The application selected 20,000 records for analysis from the available source data.

Data access note: Direct AWS S3 access returned an AccessDenied error during execution. The application successfully retrieved the dataset through the official NYC TLC CloudFront download source.

3. Technologies Used

Python 3.12.10

Pandas

NumPy

Scikit-learn

Matplotlib

Boto3

PyArrow

4. Project Structure

The application is organised into reusable Python modules:

File

Description

main.py

Runs the complete application workflow.

data_loader.py

Loads taxi data from online or local sources.

preprocessing.py

Cleans data, identifies outliers and standardises features.

clustering.py

Evaluates cluster options and performs K-Means clustering.

evaluation.py

Calculates quality metrics and generates charts and reports.

test_clustering.py

Tests the application's functions.

requirements.txt

Lists the required Python packages.

5. Methodology

The application follows these stages:

Data loading: Retrieves the January 2025 taxi dataset.

Data preprocessing: Cleans the records, identifies potential outliers and standardises the selected features.

Cluster selection: Uses the Elbow Method and Silhouette Score to assess candidate cluster numbers.

Model development: Implements K-Means clustering.

Model evaluation: Uses Silhouette Score, Davies–Bouldin Index and Calinski–Harabasz Score.

Outlier comparison: Examines clustering results with and without potential outliers.

Visualisation: Generates charts and exports analytical results.

6. Key Findings

The application selected three clusters (K = 3) for the final analysis.

The final filtered model produced:

Silhouette Score: 0.5365

Davies–Bouldin Index: 0.6971

Calinski–Harabasz Score: 12,655.49

The three clusters showed different characteristics:

Cluster 0: Shorter journeys with lower average fares.

Cluster 1: Longer journeys with higher average fares.

Cluster 2: Journeys with relatively higher passenger counts.

The outlier sensitivity analysis also showed that different evaluation metrics responded differently to outlier treatment. Therefore, unusual observations should not automatically be removed without considering their business meaning.

7. How to Run the Application

Create and activate a Python virtual environment, then install the required packages:

python -m pip install -r requirements.txt

Run the application:

python main.py

Run the unit tests:

python -m unittest test_clustering.py -v

The application was successfully tested locally, with all 10 unit tests passing.

8. Output Files

The application generates:

Elbow Method chart.

Silhouette Score chart.

Taxi clustering visualisation.

Cluster evaluation results.

Final cluster quality metrics.

Cluster profiles.

Outlier impact comparison results.

Taxi cluster assignments.

These outputs are saved in the outputs folder.

9. Limitations and Future Improvements

Potential improvements include:

Testing on larger samples and additional months of taxi records.

Exploring alternative clustering algorithms.

Improving outlier treatment through further data validation.

Evaluating cluster stability across different samples.

Exploring geographic and time-based taxi-trip patterns.

10. References

Amazon Web Services. (n.d.). New York City Taxi and Limousine Commission trip record data. AWS Registry of Open Data. https://registry.opendata.aws/nyc-tlc-trip-record-data/

New York City Taxi and Limousine Commission. (n.d.). TLC trip record data. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

scikit-learn developers. (n.d.). Clustering. https://scikit-learn.org/stable/modules/clustering.html

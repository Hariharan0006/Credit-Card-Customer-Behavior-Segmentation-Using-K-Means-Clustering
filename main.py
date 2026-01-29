"""
Customer Segmentation K-Means Clustering Flask App
Advanced clustering with optimization for business success criteria (Silhouette Score ≥ 0.6)
"""

from flask import Flask, render_template_string, request, send_file, jsonify
from typing import Tuple, Dict, List
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, silhouette_samples
from sklearn.decomposition import PCA
import os
import sys
import json
import io
import base64

# Configuration
ARTIFACTS_DIR = 'artifacts'
DEFAULT_DATA_FILE = 'newtest.csv'
MIN_CLUSTERS = 2
MAX_CLUSTERS = 12
DEFAULT_CLUSTERS = 4
PORT = 8001
RANDOM_STATE = 42
SUCCESS_THRESHOLD = 0.6  # Business success criteria

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size


class AdvancedClusteringService:
    """Advanced service for optimized K-Means clustering with business success criteria."""
    
    CLUSTER_COLORS = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f'
    ]
    
    @staticmethod
    def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
        """Advanced preprocessing with outlier handling and feature optimization."""
        df_proc = df.copy()
        
        # Drop ID columns
        id_cols = [col for col in df_proc.columns if 'ID' in col.upper()]
        df_proc = df_proc.drop(columns=id_cols, errors='ignore')
        
        # Remove non-numeric columns
        df_proc = df_proc.select_dtypes(include=[np.number])
        
        # Handle missing values using median (robust to outliers)
        df_proc = df_proc.fillna(df_proc.median())
        
        # Remove zero-variance columns (no information)
        df_proc = df_proc.loc[:, df_proc.std() > 0]
        
        # Remove highly correlated features (keep one from each pair)
        corr_matrix = df_proc.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
        df_proc = df_proc.drop(columns=to_drop, errors='ignore')
        
        return df_proc
    
    @staticmethod
    def find_optimal_clusters(X_scaled: np.ndarray, k_range: range = range(2, 13)) -> Tuple[int, Dict]:
        """Find optimal number of clusters using silhouette analysis."""
        silhouette_scores = {}
        davies_bouldin_scores = {}
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20, max_iter=500)
            labels = kmeans.fit_predict(X_scaled)
            
            silhouette_scores[k] = silhouette_score(X_scaled, labels)
            davies_bouldin_scores[k] = davies_bouldin_score(X_scaled, labels)
        
        # Find best k (highest silhouette score)
        best_k = max(silhouette_scores, key=silhouette_scores.get)
        
        return best_k, {
            'silhouette_scores': silhouette_scores,
            'davies_bouldin_scores': davies_bouldin_scores,
            'best_k': best_k,
            'best_silhouette': silhouette_scores[best_k]
        }
    
    @staticmethod
    def perform_clustering(df: pd.DataFrame, k: int, auto_optimize: bool = False) -> Tuple[np.ndarray, pd.DataFrame, pd.Series, Dict, pd.DataFrame]:
        """Perform optimized K-Means clustering with enhanced metrics."""
        # Preprocess
        df_proc = AdvancedClusteringService.preprocess_data(df)

        if df_proc.empty:
            raise ValueError('No numeric data available after preprocessing')
        
        # Use RobustScaler for better handling of outliers
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(df_proc.values)
        
        # Auto-optimize cluster count if requested
        optimal_k = k
        optimization_info = None
        if auto_optimize:
            optimal_k, optimization_info = AdvancedClusteringService.find_optimal_clusters(X_scaled)
        
        # K-Means with optimized parameters
        kmeans = KMeans(
            n_clusters=optimal_k,
            random_state=RANDOM_STATE,
            n_init=20,  # More initializations for robustness
            max_iter=500,  # More iterations for convergence
            init='k-means++'  # Better initialization
        )
        labels = kmeans.fit_predict(X_scaled)
        
        # Create profiles
        df_proc['Cluster'] = labels
        profile = df_proc.groupby('Cluster').mean().reset_index()
        counts = pd.Series(labels).value_counts().sort_index()
        
        # Calculate comprehensive metrics
        silhouette_avg = silhouette_score(X_scaled, labels)
        silhouette_vals = silhouette_samples(X_scaled, labels)
        
        metrics = {
            'inertia': float(kmeans.inertia_),
            'silhouette': float(silhouette_avg),
            'davies_bouldin': float(davies_bouldin_score(X_scaled, labels)),
            'calinski_harabasz': float(calinski_harabasz_score(X_scaled, labels)),
            'silhouette_per_cluster': {int(i): float(silhouette_vals[labels == i].mean()) for i in np.unique(labels)},
            'success_status': 'PASS' if silhouette_avg >= SUCCESS_THRESHOLD else 'NEEDS_IMPROVEMENT',
            'success_threshold': SUCCESS_THRESHOLD,
            'optimization_info': optimization_info,
            'actual_k': optimal_k
        }
        
        return labels, profile, counts, metrics, df_proc
    
    @staticmethod
    def get_recommendations(metrics: Dict) -> List[str]:
        """Generate business recommendations based on metrics."""
        recommendations = []
        silhouette = metrics['silhouette']
        
        if silhouette < 0.3:
            recommendations.append('⚠️ Clustering quality is poor. Consider: increasing clusters, removing outliers, or feature engineering')
        elif silhouette < 0.5:
            recommendations.append('📊 Clustering quality is fair. Data may need feature normalization or outlier removal')
        elif silhouette < SUCCESS_THRESHOLD:
            recommendations.append('✓ Clustering quality is good, close to business threshold')
        else:
            recommendations.append('✅ EXCELLENT: Clustering meets business success criteria (Silhouette ≥ 0.6)')
        
        # Check cluster balance
        sizes = list(metrics.get('silhouette_per_cluster', {}).values())
        if sizes and max(sizes) - min(sizes) > 0.3:
            recommendations.append('⚙️ Clusters have imbalanced quality. Consider resampling or adjusting cluster count')
        
        return recommendations


# HTML Template
HTML_TEMPLATE = '''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">

  <title>Customer Segmentation</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      font-family: Georgia, Garamond, serif;
      background: linear-gradient(135deg, #ff8c00 0%, #1a1a1a 100%);
      padding: 30px 20px;
      min-height: 100vh;
    }
    .container { max-width: 1000px; margin: 0 auto; }
    .header {
      background: white;
      padding: 40px;
      border-radius: 8px;
      margin-bottom: 30px;
      text-align: center;
      box-shadow: 0 10px 30px rgba(255, 140, 0, 0.2);
      border-top: 4px solid #ff8c00;
    }
    .header h1 {
      font-size: 32px;
      background: linear-gradient(135deg, #ff8c00, #1a1a1a);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      margin-bottom: 8px;
      font-weight: 700;
    }
    .header p { color: #666; font-size: 14px; }
    .section {
      background: white;
      padding: 30px;
      border-radius: 8px;
      margin-bottom: 20px;
      box-shadow: 0 10px 30px rgba(255, 140, 0, 0.15);
      border-left: 4px solid #ff8c00;
    }
    .section h2 {
      font-size: 18px;
      color: #ff8c00;
      margin-bottom: 20px;
      border-bottom: 2px solid #ff8c00;
      padding-bottom: 15px;
      font-weight: 700;
    }
    .section h3 {
      font-size: 15px;
      color: #ff8c00;
      margin: 25px 0 15px 0;
      font-weight: 700;
    }
    .form-group { margin-bottom: 20px; }
    label {
      display: block;
      font-size: 13px;
      font-weight: 600;
      color: #333;
      margin-bottom: 8px;
    }
    input[type="number"],
    input[type="file"] {
      width: 100%;
      padding: 10px;
      border: 2px solid #e0e0e0;
      border-radius: 6px;
      font-size: 13px;
      font-family: Georgia, serif;
      transition: all 0.3s;
    }
    input:focus {
      outline: none;
      border-color: #ff8c00;
      background: #fff9f0;
      box-shadow: 0 0 0 3px rgba(255, 140, 0, 0.1);
    }
    button {
      background: linear-gradient(135deg, #ff8c00 0%, #1a1a1a 100%);
      color: white;
      padding: 12px 24px;
      border: none;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 700;
      width: 100%;
      transition: all 0.3s;
      font-family: Georgia, serif;
      box-shadow: 0 4px 15px rgba(255, 140, 0, 0.3);
    }
    button:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(255, 140, 0, 0.4);
    }
    .badges {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-bottom: 25px;
    }
    .badge {
      padding: 10px;
      border-radius: 6px;
      color: white;
      font-size: 11px;
      font-weight: 700;
      text-align: center;
      box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .metrics-btn {
      background: linear-gradient(135deg, #1a1a1a 0%, #ff8c00 100%);
      margin-top: 20px !important;
    }
    .metrics-section {
      background: linear-gradient(135deg, #fff9f0 0%, #ffe8cc 100%);
      border: 2px solid #ff8c00;
      border-radius: 8px;
      padding: 20px;
      margin-top: 20px;
      display: none;
    }
    .metrics-section.active { display: block; }
    .metric-item {
      background: white;
      padding: 12px 15px;
      margin: 8px 0;
      border-left: 4px solid #ff8c00;
      border-radius: 4px;
      font-size: 13px;
    }
    .metric-label {
      font-weight: 700;
      color: #1a1a1a;
      display: inline-block;
      width: 200px;
    }
    .metric-value {
      color: #ff8c00;
      font-weight: 600;
      font-family: 'Courier New', monospace;
    }
    .table-wrapper {
      overflow-x: auto;
      margin-top: 20px;
      border-radius: 6px;
      border: 1px solid #e0e0e0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      min-width: 600px;
    }
    th, td {
      border: 1px solid #e0e0e0;
      padding: 8px;
      text-align: left;
      white-space: nowrap;
    }
    th {
      background: linear-gradient(135deg, #ff8c00 0%, #1a1a1a 100%);
      font-weight: 700;
      color: white;
    }
    tr:nth-child(even) { background: #fff9f0; }
    tr:hover { background: #ffe8cc; }
    .download {
      display: inline-block;
      background: linear-gradient(135deg, #ff8c00 0%, #1a1a1a 100%);
      color: white;
      padding: 11px 24px;
      text-decoration: none;
      border-radius: 6px;
      margin-top: 20px;
      font-size: 13px;
      font-weight: 700;
      transition: all 0.3s;
      box-shadow: 0 4px 15px rgba(255, 140, 0, 0.3);
    }
    .download:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(255, 140, 0, 0.4);
    }
    .info { color: #666; font-size: 12px; margin-bottom: 15px; line-height: 1.6; }
    .error {
      background: #ff6b6b;
      border-left: 4px solid #ff5252;
      padding: 15px;
      border-radius: 6px;
      color: white;
      font-size: 13px;
      margin-bottom: 20px;
    }
    .success-section {
      background: #f0f9ff !important;
      margin: 20px 0;
    }
    .success-badge {
      display: inline-block;
      padding: 8px 16px;
      border-radius: 20px;
      font-weight: 700;
      font-size: 12px;
      margin: 10px 0;
    }
    .success-badge.pass {
      background: #11998e;
      color: white;
    }
    .success-badge.warn {
      background: #ff8c00;
      color: white;
    }
  </style>
  <script>
    function toggleMetrics() {
      const panel = document.getElementById('metrics-panel');
      const button = event.target;
      if (panel.classList.contains('active')) {
        panel.classList.remove('active');
        button.textContent = 'Show Evaluation Metrics';
      } else {
        panel.classList.add('active');
        button.textContent = 'Hide Evaluation Metrics';
      }
    }
  </script>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>Customer Segmentation</h1>
      <p>K-Means Clustering Analysis</p>
    </div>
    <div class="section">
      <h2>Configuration</h2>
      <form method="POST" enctype="multipart/form-data">
        <div class="form-group">
          <label for="k">Number of Clusters (2-12)</label>
          <input type="number" id="k" name="k" value="4" min="2" max="12" required>
        </div>
        <div class="form-group">
          <label>
            <input type="checkbox" name="auto_optimize" value="true">
            Auto-Optimize Cluster Count (Find Best K)
          </label>
        </div>
        <div class="form-group">
          <label>Data Source</label>
          <button type="submit" name="source" value="default">Use Default Dataset</button>
        </div>
        <div class="form-group">
          <label for="file">Upload CSV File</label>
          <input type="file" id="file" name="file" accept=".csv">
          <button type="submit" style="margin-top: 10px;">Upload and Cluster</button>
        </div>
      </form>
      <p class="info">Default: newtest.csv (200 customer records) | Business Success: Silhouette ≥ 0.6</p>
    </div>
    {{ results | safe }}
  </div>
</body>
</html>'''
def generate_plots(df_proc: pd.DataFrame, labels: np.ndarray, profile: pd.DataFrame, counts: pd.Series, metrics: Dict) -> str:
    """Generate four static plots and return HTML with embedded base64 PNGs.
    Plots: 1) Silhouette per-cluster bar, 2) PCA 2D scatter, 3) Cluster centers bar chart, 4) Feature distribution histogram.
    If plotting libraries are missing, return an explanatory message instead of images.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except Exception:
        return '<div class="section"><p class="info">Plotting libraries not available (matplotlib/seaborn). Install them to view visuals.</p></div>'

    plots = []

    # 1) Silhouette per-cluster bar
    try:
        sil_per = metrics.get('silhouette_per_cluster', {})
        fig, ax = plt.subplots(figsize=(6, 3))
        clusters_sorted = sorted(sil_per.keys())
        values = [sil_per[c] for c in clusters_sorted]
        sns.barplot(x=[f'Cluster {int(c)}' for c in clusters_sorted], y=values, palette='tab10', ax=ax)
        ax.set_title('Average Silhouette per Cluster')
        ax.set_ylim(-1, 1)
        ax.set_ylabel('Silhouette')
        buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format='png'); plt.close(fig); buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
    except Exception:
        pass

    # 2) PCA 2D scatter
    try:
        X = df_proc.values
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        X2 = pca.fit_transform(X)
        fig, ax = plt.subplots(figsize=(6, 3))
        palette = sns.color_palette('tab10', n_colors=len(np.unique(labels)))
        for cid, color in zip(sorted(np.unique(labels)), palette):
            mask = labels == cid
            ax.scatter(X2[mask, 0], X2[mask, 1], label=f'Cluster {int(cid)}', s=20, color=color, alpha=0.7)
        ax.set_title('PCA (2D) Scatter by Cluster')
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.legend(loc='best', fontsize='small')
        buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format='png'); plt.close(fig); buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
    except Exception:
        pass

    # 3) Cluster centers bar chart (top features)
    try:
        cols = [c for c in profile.columns if c.lower() not in ['cluster']]
        if len(cols) > 0:
            variances = profile[cols].var().sort_values(ascending=False)
            top = list(variances.index[:6])
            fig, ax = plt.subplots(figsize=(6, 3))
            profile_melt = profile.melt(id_vars=profile.columns[0], value_vars=top, var_name='feature', value_name='value')
            sns.barplot(x='feature', y='value', hue=profile.columns[0], data=profile_melt, ax=ax)
            ax.set_title('Cluster Centers (Top Features)')
            ax.set_xlabel('Feature'); ax.set_ylabel('Mean Value')
            ax.legend(title='Cluster', bbox_to_anchor=(1.02, 1), loc='upper left')
            buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format='png'); plt.close(fig); buf.seek(0)
            plots.append(base64.b64encode(buf.read()).decode('utf-8'))
    except Exception:
        pass

    # 4) Feature distribution histogram (first numeric column) by cluster
    try:
        if df_proc.shape[1] > 0:
            feat = df_proc.columns[0]
            fig, ax = plt.subplots(figsize=(6, 3))
            for cid in sorted(np.unique(labels)):
                sns.kdeplot(df_proc[labels == cid][feat], label=f'Cluster {int(cid)}', ax=ax, fill=False)
            ax.set_title(f'Distribution of {feat} by Cluster')
            ax.set_xlabel(feat)
            ax.legend(loc='best', fontsize='small')
            buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format='png'); plt.close(fig); buf.seek(0)
            plots.append(base64.b64encode(buf.read()).decode('utf-8'))
    except Exception:
        pass

    # Build HTML grid (2x2)
    html = '<div class="section"><h3 style="color: #ff8c00;">Visual Diagnostics (4 plots)</h3>'
    html += '<div style="display:flex;flex-wrap:wrap;gap:10px;">'
    captions = [
        'Average silhouette per cluster — identifies weak clusters',
        'PCA 2D scatter — cluster separability in 2D',
        'Cluster centers for top features — feature importance per cluster',
        'Feature distribution by cluster — overlap and separation'
    ]
    for i, img in enumerate(plots[:4]):
        html += f'<div style="flex:1 1 48%;background:white;padding:8px;border-radius:6px;border:1px solid #eee;"><img src="data:image/png;base64,{img}" style="width:100%;height:auto;border-radius:4px;"/><p style="font-size:12px;color:#444;margin-top:6px;">{captions[i]}</p></div>'
    html += '</div></div>'
    return html



@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page - form and results."""
    results = ''
    
    if request.method == 'POST':
        try:
            # Get cluster count
            k = int(request.form.get('k', DEFAULT_CLUSTERS))
            k = max(MIN_CLUSTERS, min(k, MAX_CLUSTERS))
            
            # Check auto-optimize flag
            auto_optimize = request.form.get('auto_optimize') == 'true'
            
            # Get data source
            df = None
            source = 'Default Dataset'
            
            if 'file' in request.files and request.files['file'].filename:
                file = request.files['file']
                try:
                    df = pd.read_csv(file)
                    source = 'Uploaded File'
                except Exception as e:
                    return render_template_string(
                        HTML_TEMPLATE,
                        results=f'<div class="section"><div class="error">Invalid CSV: {str(e)}</div></div>'
                    ), 400
            else:
                df = pd.read_csv(DEFAULT_DATA_FILE)
                source = 'Default Dataset'
            
            # Perform clustering
            clusters, profile, counts, metrics, df_proc = AdvancedClusteringService.perform_clustering(df, k, auto_optimize)
            
            # Save results
            df['Cluster'] = clusters
            output_path = os.path.join(ARTIFACTS_DIR, 'clustered.csv')
            df.to_csv(output_path, index=False)
            
            # Get recommendations
            recommendations = AdvancedClusteringService.get_recommendations(metrics)

            # Generate diagnostic plots (4 static visuals)
            plots_html = generate_plots(df_proc, clusters, profile, counts, metrics)

            # Render results (include plots)
            results = render_results(metrics, counts, profile, len(df), source, recommendations, plots_html)
        
        except ValueError as e:
            results = f'<div class="section"><div class="error">Error: {str(e)}</div></div>'
        except FileNotFoundError as e:
            results = f'<div class="section"><div class="error">File not found: {str(e)}</div></div>'
        except Exception as e:
            results = f'<div class="section"><div class="error">Error: {str(e)}</div></div>'
    
    return render_template_string(HTML_TEMPLATE, results=results)


@app.route('/download')
def download():
    """Download segmented data."""
    try:
        filepath = os.path.join(ARTIFACTS_DIR, 'clustered.csv')
        return send_file(filepath, mimetype='text/csv', as_attachment=True, download_name='clustered.csv')
    except FileNotFoundError:
        return 'File not found', 404
    except Exception as e:
        return f'Download error: {str(e)}', 500


def render_results(metrics: Dict, counts, profile: pd.DataFrame, total: int, source: str, recommendations: List[str], plots_html: str = '') -> str:
    """Render clustering results with business success criteria."""
    colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f'
    ]
    
    # Success badge
    success_status = metrics['success_status']
    success_color = '#11998e' if success_status == 'PASS' else '#ff8c00'
    success_icon = '✅' if success_status == 'PASS' else '⚠️'
    silhouette = metrics['silhouette']
    threshold = metrics['success_threshold']
    
    # Badges
    badges_html = '<div class="badges">'
    for cluster_id, count in counts.items():
        pct = (int(count) / total) * 100
        color = colors[int(cluster_id) % len(colors)]
        badges_html += f'<div class="badge" style="background-color: {color};">Cluster {int(cluster_id)}: {int(count)} records ({pct:.1f}%)</div>'
    badges_html += '</div>'
    
    # Table
    table_html = '<div class="table-wrapper"><table><thead><tr><th>Cluster</th>'
    for col in profile.columns[1:]:
        table_html += f'<th>{col}</th>'
    table_html += '</tr></thead><tbody>'
    
    for _, row in profile.iterrows():
        table_html += '<tr>'
        for col in profile.columns:
            val = row[col]
            if isinstance(val, (int, float, np.integer, np.floating)):
                table_html += f'<td>{val:.2f}</td>'
            else:
                table_html += f'<td>{str(val)}</td>'
        table_html += '</tr>'
    table_html += '</tbody></table></div>'
    
    # Success criteria section
    success_section = f'''<div class="section success-section" style="border-left: 4px solid {success_color};">
    <h2 style="color: {success_color};">{success_icon} Business Success Criteria</h2>
    <div style="background: {success_color}15; padding: 15px; border-radius: 6px; margin: 15px 0;">
      <p style="font-size: 14px; margin-bottom: 10px;"><strong>Silhouette Score: {silhouette:.4f}</strong></p>
      <div style="background: white; height: 20px; border-radius: 4px; overflow: hidden; margin: 10px 0;">
        <div style="background: {success_color}; height: 100%; width: {min(silhouette/1, 1)*100}%; transition: width 0.3s;"></div>
      </div>
      <p style="font-size: 12px; color: #666;">Target: {threshold:.1f} | Status: <strong style="color: {success_color};">{success_status}</strong></p>
    </div>'''
    
    # Metrics
    metrics_html = f'''<div class="metrics-section active" id="metrics-panel">
    <h3 style="color: #1a1a1a; margin-bottom: 15px;">Detailed Evaluation Metrics</h3>
    <div class="metric-item">
      <span class="metric-label">Silhouette Score:</span>
      <span class="metric-value">{metrics['silhouette']:.4f}</span>
      <span style="color: #999; font-size: 11px;"> (range: -1 to 1, higher is better)</span>
    </div>
    <div class="metric-item">
      <span class="metric-label">Inertia (Within-Cluster):</span>
      <span class="metric-value">{metrics['inertia']:.2f}</span>
      <span style="color: #999; font-size: 11px;"> (lower is better)</span>
    </div>
    <div class="metric-item">
      <span class="metric-label">Davies-Bouldin Index:</span>
      <span class="metric-value">{metrics['davies_bouldin']:.4f}</span>
      <span style="color: #999; font-size: 11px;"> (lower is better)</span>
    </div>
    <div class="metric-item">
      <span class="metric-label">Calinski-Harabasz:</span>
      <span class="metric-value">{metrics['calinski_harabasz']:.2f}</span>
      <span style="color: #999; font-size: 11px;"> (higher is better)</span>
    </div>'''
    
    # Per-cluster silhouette scores
    if 'silhouette_per_cluster' in metrics:
        metrics_html += '<div style="margin-top: 15px;"><strong style="color: #1a1a1a;">Silhouette Score per Cluster:</strong>'
        for cluster_id, sil_score in metrics['silhouette_per_cluster'].items():
            metrics_html += f'<div class="metric-item"><span class="metric-label">Cluster {int(cluster_id)}:</span><span class="metric-value">{sil_score:.4f}</span></div>'
        metrics_html += '</div>'
    
    metrics_html += '</div><button class="metrics-btn" onclick="toggleMetrics()">Hide Metrics</button>'
    
    # Recommendations
    recommendations_html = '<div style="margin-top: 20px; padding: 15px; background: #fff9f0; border-left: 4px solid #ff8c00; border-radius: 6px;">'
    recommendations_html += '<h4 style="color: #1a1a1a; margin-bottom: 10px;">Business Recommendations:</h4>'
    for rec in recommendations:
        recommendations_html += f'<p style="font-size: 12px; margin: 8px 0; color: #333;">{rec}</p>'
    recommendations_html += '</div>'
    
    success_section += metrics_html + recommendations_html + '</div>'
    
    return f'''<div class="section">
<h2>Results</h2>
<p class="info">Source: {source} | Clusters: {metrics['actual_k']} | Total Records: {total}</p>
{badges_html}
<h3>Cluster Profiles</h3>
{table_html}
  {plots_html}
<button class="metrics-btn" onclick="toggleMetrics()">Show Metrics</button>
{success_section}
<a href="/download" class="download">Download Segmented Data</a>
</div>'''


if __name__ == '__main__':
    print(f'Starting Flask server on http://localhost:{PORT}', file=sys.stderr, flush=True)
    app.run(host='0.0.0.0', port=PORT, debug=False)

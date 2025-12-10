import argparse
import json
import os
import pdb

import torch
import matplotlib.pyplot as plt
from collections import Counter
from datasets import Dataset


def parse_args():
    argparser = argparse.ArgumentParser(
        description='Script for reading sorted CSV and counting domains')
    argparser.add_argument('--train_file_names', type=str,
                          nargs='+', help='The path to the score file')
    argparser.add_argument('--train_files', type=str, nargs='+',
                          help='The path of the training file that corresponds to the score file')
    argparser.add_argument('--target_task_names', type=str,
                          nargs='+', help='The name of the target task')
    argparser.add_argument('--selected_data_output_path', type=str,
                          default='$SCRATCH/blah/selected_data',
                          help='The path to the output')
    argparser.add_argument('--percentage', type=float, default=0.2,
                          help='The percentage of the data to analyze (default: 0.2)')
    argparser.add_argument('--write_top_math', type=int, default=None,
                          help='Write top N math datapoints to a new jsonl file (default: None)')
    argparser.add_argument('--write_top_math_and_science', nargs=2, type=int, default=None,
                          metavar=('N_MATH', 'K_SCIENCE'),
                          help='Write top N math and top K science datapoints to a new jsonl file (default: None)')
    argparser.add_argument('--debug_dataset', action='store_true',
                          help='Create dataset object and drop into pdb for debugging')
    argparser.add_argument('--plot_domain_distribution', type=float, default=None,
                          help='Plot domain distribution across top percentages. Provide step size p (e.g., 0.05 for 5%% increments). If not provided, plotting is disabled.')

    args = argparser.parse_args()
    return args


def write_top_math_datapoints(sorted_index, data_from, all_lines, train_file_path, 
                               target_task, n=500):
    """
    Write the top N scoring math datapoints to a new jsonl file.
    
    Args:
        sorted_index: Tensor of sorted indices (already sorted by score descending)
        data_from: Tensor indicating which file each entry came from
        all_lines: List of lists containing dataset lines
        train_file_path: Path to the original train file (to determine output directory)
        target_task: Target task name (for filename)
        n: Number of top math datapoints to write (default: 500)
    """
    math_entries = []
    
    # Iterate through all entries (already sorted by score descending)
    for idx, data_from_idx in zip(sorted_index.tolist(), data_from.tolist()):
        try:
            # Access data using all_lines[data_from][index]
            line = all_lines[data_from_idx][idx]
            if line.strip():
                data = json.loads(line)
                if data.get('domain') == 'math':
                    math_entries.append(line)
                    if len(math_entries) >= n:
                        break
        except:
            pass
    
    # Write to file in the same directory as train_file_path
    train_file_dir = os.path.dirname(train_file_path)
    output_filename = f"openthoughts-math-in-{target_task}-{n}.jsonl"
    output_path = os.path.join(train_file_dir, output_filename)
    
    with open(output_path, 'w', encoding='utf-8', errors='ignore') as f:
        for line in math_entries:
            f.write(line)
    
    print(f"\nWrote {len(math_entries)} top math datapoints to: {output_path}")
    return output_path


def write_top_math_and_science(sorted_index, data_from, all_lines, train_file_path, 
                                target_task, n_math=500, k_science=500):
    """
    Write the top N math and top K science datapoints to a new jsonl file.
    
    Args:
        sorted_index: Tensor of sorted indices (already sorted by score descending)
        data_from: Tensor indicating which file each entry came from
        all_lines: List of lists containing dataset lines
        train_file_path: Path to the original train file (to determine output directory)
        target_task: Target task name (for filename)
        n_math: Number of top math datapoints to write (default: 500)
        k_science: Number of top science datapoints to write (default: 500)
    """
    math_entries = []
    science_entries = []
    
    # Iterate through all entries (already sorted by score descending)
    for idx, data_from_idx in zip(sorted_index.tolist(), data_from.tolist()):
        try:
            # Access data using all_lines[data_from][index]
            line = all_lines[data_from_idx][idx]
            if line.strip():
                data = json.loads(line)
                domain = data.get('domain')
                
                if domain == 'math' and len(math_entries) < n_math:
                    math_entries.append(line)
                elif domain == 'science' and len(science_entries) < k_science:
                    science_entries.append(line)
                
                # Stop if we have enough of both
                if len(math_entries) >= n_math and len(science_entries) >= k_science:
                    break
        except:
            pass
    
    # Combine math and science entries
    all_entries = math_entries + science_entries
    
    # Write to file in the same directory as train_file_path
    train_file_dir = os.path.dirname(train_file_path)
    output_filename = f"openthoughts-top-math-{n_math}-science-{k_science}-for-{target_task}.jsonl"
    output_path = os.path.join(train_file_dir, output_filename)
    
    with open(output_path, 'w', encoding='utf-8', errors='ignore') as f:
        for line in all_entries:
            f.write(line)
    
    print(f"\nWrote {len(math_entries)} top math and {len(science_entries)} top science datapoints to: {output_path}")
    return output_path


def get_top_percent_dataset(sorted_index, data_from, all_lines, percentage, total_samples):
    """
    Get the top percentage of datapoints as a HuggingFace Dataset object.
    
    Args:
        sorted_index: Tensor of sorted indices (already sorted by score descending)
        data_from: Tensor indicating which file each entry came from
        all_lines: List of lists containing dataset lines
        percentage: Percentage of top datapoints to include (e.g., 0.2 for 20%)
        total_samples: Total number of samples
        
    Returns:
        HuggingFace Dataset object containing the top percentage of datapoints
    """
    max_samples = int(percentage * total_samples)
    
    # Get top N% entries (same as write_selected_data.py: sorted_index[:args.max_samples])
    final_index_list = sorted_index[:max_samples].tolist()
    final_data_from = data_from[:max_samples].tolist()
    
    # Collect all entries
    dataset_entries = []
    for index, data_from_idx in zip(final_index_list, final_data_from):
        try:
            # Same as write_selected_data.py: all_lines[data_from][index]
            line = all_lines[data_from_idx][index]
            if line.strip():
                data = json.loads(line)
                dataset_entries.append(data)
        except:
            pass
    
    # Create HuggingFace Dataset
    dataset = Dataset.from_list(dataset_entries)
    
    print(f"Created dataset with {len(dataset)} entries (top {percentage*100}%)")
    print(f"Dataset features: {dataset.features}")
    
    # Drop into pdb
    pdb.set_trace()
    
    return dataset


def plot_domain_counts_by_percentage(sorted_index, data_from, all_lines, total_samples, 
                                     step_percentage, target_task, output_path):
    """
    Plot the number of datapoints per domain for different top percentages.
    
    Args:
        sorted_index: Tensor of sorted indices (already sorted by score descending)
        data_from: Tensor indicating which file each entry came from
        all_lines: List of lists containing dataset lines
        total_samples: Total number of samples
        step_percentage: Step size for percentages (e.g., 0.05 for 5% increments)
        target_task: Target task name (for filename)
        output_path: Path to save the plot
    """
    # Generate percentage values that are multiples of step_percentage
    percentages = [0.0]
    current_pct = step_percentage
    while current_pct <= 1.0:
        percentages.append(current_pct)
        current_pct += step_percentage
    
    # First pass: collect all domains that appear in the data
    all_domains = set()
    for index, data_from_idx in zip(sorted_index.tolist(), data_from.tolist()):
        try:
            line = all_lines[data_from_idx][index]
            if line.strip():
                data = json.loads(line)
                domain = data.get('domain', 'unknown')
                all_domains.add(domain)
        except:
            pass
    
    # Track domain counts for each percentage
    domain_data = {domain: [] for domain in all_domains}
    
    # Process each percentage
    for pct in percentages:
        max_samples = int(pct * total_samples)
        
        # Get top N% entries
        final_index_list = sorted_index[:max_samples].tolist()
        final_data_from = data_from[:max_samples].tolist()
        
        # Count domains in this top percentage
        domain_counts = Counter()
        for index, data_from_idx in zip(final_index_list, final_data_from):
            try:
                line = all_lines[data_from_idx][index]
                if line.strip():
                    data = json.loads(line)
                    domain = data.get('domain', 'unknown')
                    domain_counts[domain] += 1
            except:
                pass
        
        # Store counts for each domain (use 0 if domain not in this percentage)
        for domain in all_domains:
            count = domain_counts.get(domain, 0)
            domain_data[domain].append(count)
    
    # Get the top 3 domains by total count (for the three lines)
    total_domain_counts = {domain: sum(counts) for domain, counts in domain_data.items()}
    top_3_domains = sorted(total_domain_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    top_3_domain_names = [domain for domain, _ in top_3_domains]
    
    # Fixed color mapping for domains (consistent across tasks)
    domain_colors = {
        'math': '#1f77b4',      # Blue
        'science': '#ff7f0e',   # Orange
        'code': '#2ca02c',      # Green
        'unknown': '#9467bd',   # Purple
    }
    # Default colors for any other domains
    default_colors = ['#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']  # Brown, Pink, Gray, Olive, Cyan
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    
    for i, domain in enumerate(top_3_domain_names):
        if domain in domain_data:
            counts = domain_data[domain]
            # Use fixed color if domain is in mapping, otherwise use default
            if domain in domain_colors:
                color = domain_colors[domain]
            else:
                # Use a default color based on index for unmapped domains
                color = default_colors[i % len(default_colors)]
            plt.plot([p * 100 for p in percentages], counts, 
                    marker='o', label=domain, color=color, linewidth=2)
    
    plt.xlabel('Top Percentage (%)', fontsize=12)
    plt.ylabel('Number of Datapoints', fontsize=12)
    plt.title(f'Domain Distribution Across Top Percentages - {target_task}', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"domain_distribution_{target_task}.png"
    plot_path = os.path.join(output_path, plot_filename)
    os.makedirs(output_path, exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nSaved domain distribution plot to: {plot_path}")
    return plot_path



if __name__ == "__main__":
    args = parse_args()
    assert len(args.train_file_names) == len(args.train_files)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_train_files = len(args.train_file_names)

    for target_task in args.target_task_names:
        output_path = os.path.join(args.selected_data_output_path, target_task)
        output_path = os.path.expandvars(output_path)

        # Load score files to get num_samples (same as write_selected_data.py)
        score_paths = [os.path.join(
            output_path, f"{task_name}_influence_score.pt") for task_name in args.train_file_names]
        num_samples = []
        for score_path in score_paths:
            num_samples.append(
                len(torch.load(score_path, map_location=device)))

        total_samples = sum(num_samples)
        max_samples = int(args.percentage * total_samples)

        # Load all scores and concatenate (same as write_selected_data.py)
        all_scores = []
        for score_path, train_file in zip(score_paths, args.train_files):
            score = torch.load(score_path, map_location=device)
            all_scores.append(score)
        all_scores = torch.cat(all_scores, dim=0)

        # Sort the scores and get corresponding data index (same as write_selected_data.py)
        file_specific_index = torch.cat(
            [torch.arange(line_num) for line_num in num_samples]).to(device)
        data_from = torch.cat([torch.ones(line_num, dtype=torch.long)
                              * i for i, line_num in enumerate(num_samples)]).to(device)
        sorted_scores, sorted_index = torch.sort(
            all_scores, dim=0, descending=True)

        # Reorder data_from and sorted_index (same as write_selected_data.py)
        data_from = data_from[sorted_index]
        sorted_index = file_specific_index[sorted_index]

        # Read dataset files (same as write_selected_data.py: file.readlines()[:num_samples[i]])
        all_lines = []
        for i, train_file in enumerate(args.train_files):
            train_file = os.path.expandvars(train_file)
            with open(train_file, 'r', encoding='utf-8', errors='ignore') as file:
                all_lines.append(file.readlines()[:num_samples[i]])

        # Get top N% entries (same as write_selected_data.py: sorted_index[:args.max_samples])
        final_index_list = sorted_index[:max_samples].tolist()
        final_data_from = data_from[:max_samples].tolist()

        # Count domains (instead of writing to file)
        domain_counts = Counter()
        for index, data_from_idx in zip(final_index_list, final_data_from):
            try:
                # Same as write_selected_data.py: all_lines[data_from][index]
                line = all_lines[data_from_idx][index]
                if line.strip():
                    data = json.loads(line)
                    domain = data.get('domain', 'unknown')
                    domain_counts[domain] += 1
            except:
                pass

        # Print results
        print(f"Target task: {target_task}")
        print(f"Top {args.percentage*100}% ({max_samples} entries):")
        print("Domain counts:")
        for domain, count in domain_counts.most_common():
            print(f"  {domain}: {count}")
        
        # Write top N math datapoints if requested
        if args.write_top_math is not None:
            train_file_path = os.path.expandvars(args.train_files[0])
            write_top_math_datapoints(
                sorted_index, data_from, all_lines, train_file_path, 
                target_task, n=args.write_top_math
            )
        
        # Write top N math and top K science datapoints if requested
        if args.write_top_math_and_science is not None:
            n_math, k_science = args.write_top_math_and_science
            train_file_path = os.path.expandvars(args.train_files[0])
            write_top_math_and_science(
                sorted_index, data_from, all_lines, train_file_path, 
                target_task, n_math=n_math, k_science=k_science
            )
        
        # Create dataset object and drop into pdb if requested
        if args.debug_dataset:
            dataset = get_top_percent_dataset(
                sorted_index, data_from, all_lines, args.percentage, total_samples
            )
        
        # Plot domain distribution across percentages if requested
        if args.plot_domain_distribution is not None:
            plot_domain_counts_by_percentage(
                sorted_index, data_from, all_lines, total_samples,
                args.plot_domain_distribution, target_task, output_path
            )

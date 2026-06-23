#!/usr/bin/env python3
"""
Script to modify timestamps in TUM trajectory files.
TUM format: timestamp x y z qx qy qz qw
"""

import argparse
import sys


def modify_trajectory_timestamps(input_file, output_file, time_offset, inplace=False):
    """
    Modify timestamps in a TUM trajectory file by adding an offset.
    
    Args:
        input_file: Path to input TUM trajectory file
        output_file: Path to output file (if None, uses input_file with '_offset' suffix)
        time_offset: Time offset in seconds (float or int, can be negative)
        inplace: If True, overwrite the input file
    """
    if inplace:
        output_file = input_file
    elif output_file is None:
        output_file = input_file.replace('.txt', '_offset.txt')
    
    try:
        with open(input_file, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
        sys.exit(1)
    
    modified_lines = []
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith('#'):
            # Keep empty lines and comments as-is
            modified_lines.append(line)
            continue
        
        try:
            parts = line.split()
            if len(parts) < 8:
                print(f"Warning: Line {line_num} has fewer than 8 columns. Skipping.")
                modified_lines.append(line)
                continue
            
            # Parse timestamp and modify
            timestamp = float(parts[0])
            new_timestamp = timestamp + time_offset
            
            # Reconstruct the line with new timestamp
            new_parts = [str(new_timestamp)] + parts[1:]
            modified_lines.append(' '.join(new_parts))
        
        except ValueError as e:
            print(f"Warning: Could not parse line {line_num}: {e}. Keeping original.")
            modified_lines.append(line)
    
    # Write output
    try:
        with open(output_file, 'w') as f:
            f.write('\n'.join(modified_lines) + '\n')
        print(f"✓ Successfully modified {len([l for l in modified_lines if l and not l.startswith('#')])} trajectory points")
        print(f"✓ Output saved to: {output_file}")
        print(f"✓ Time offset applied: {time_offset:+.6f} seconds")
    except IOError as e:
        print(f"Error: Could not write to '{output_file}': {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Modify timestamps in TUM trajectory files by applying an offset.',
        epilog='Example: python3 modify_timestamp.py gt_trajectory_tum.txt --offset -1.5'
    )
    parser.add_argument('input_file', help='Input TUM trajectory file')
    parser.add_argument('--offset', '-o', type=float, required=True,
                        help='Time offset in seconds (can be negative)')
    parser.add_argument('--output', '-out', type=str, default=None,
                        help='Output file path (default: input_file_offset.txt)')
    parser.add_argument('--inplace', '-i', action='store_true',
                        help='Overwrite the input file instead of creating a new one')
    
    args = parser.parse_args()
    
    modify_trajectory_timestamps(
        args.input_file,
        args.output,
        args.offset,
        args.inplace
    )


if __name__ == '__main__':
    main()

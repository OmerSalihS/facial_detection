"""
PGM Reader for Python
Reads PGM (Portable Gray Map) image files, supporting P2 (ASCII) and P5 (raw binary) formats.
"""

import numpy as np


class Reader:
    def __init__(self):
        self.width = 0
        self.height = 0
        self.maxval = 0
    
    def read_pgm(self, filename):
        """
        Read a PGM image file.
        
        Args:
            filename: Path to the PGM file
            
        Returns:
            2D numpy array representing the image
        """
        with open(filename, 'rb') as f:
            # Read magic number (P2 or P5)
            magic = f.readline().strip()
            if magic == b'P2':
                format_type = 'ascii'
            elif magic == b'P5':
                format_type = 'raw'
            else:
                raise ValueError(f'Unsupported PGM format: {magic}')
            
            # Skip comments
            line = f.readline()
            while line.startswith(b'#'):
                line = f.readline()
            
            # Read dimensions
            dims = line.split()
            self.width = int(dims[0])
            self.height = int(dims[1])
            
            # Read max value
            maxval_line = f.readline()
            self.maxval = int(maxval_line)
            
            # Read image data
            if format_type == 'ascii':
                data = []
                for line in f:
                    data.extend([int(x) for x in line.split()])
                image = np.array(data, dtype=np.uint8).reshape(self.height, self.width)
            else:  # raw binary
                data = f.read(self.width * self.height)
                image = np.array(list(data), dtype=np.uint8).reshape(self.height, self.width)
            
            return image


import numpy as np
import cv2
from scipy.optimize import curve_fit
from scipy.linalg import inv
import matplotlib.pyplot as plt

class MultiProjectorCalibration:
    def __init__(self, n_projectors=3, n_cameras=6):
        """
        Initialize calibration system for multiple projectors and cameras
        """
        self.n_projectors = n_projectors
        self.n_cameras = n_cameras
        self.N = 2 * n_projectors + 1  # Minimum frames for separation
        
        # Storage for calibration results
        self.camera_matrices = {}
        self.projector_matrices = {}
        self.camera_distortions = {}
        self.projector_distortions = {}
        self.gamma_values = {}
        
    def geometric_calibration(self, calibration_images, pattern_size=(9, 6)):
        """
        Perform geometric calibration for all cameras and projectors
        
        Args:
            calibration_images: Dict with camera/projector IDs as keys
            pattern_size: Tuple of (columns, rows) for calibration pattern
        """
        # Prepare object points for calibration pattern
        pattern_points = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        pattern_points[:, :2] = np.mgrid[0:pattern_size[0], 
                                         0:pattern_size[1]].T.reshape(-1, 2)
        
        # Calibrate each camera
        for cam_id in range(self.n_cameras):
            obj_points = []
            img_points = []
            
            for img in calibration_images.get(f'camera_{cam_id}', []):
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                ret, corners = cv2.findCirclesGrid(gray, pattern_size)
                
                if ret:
                    obj_points.append(pattern_points)
                    img_points.append(corners)
            
            # Camera calibration
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj_points, img_points, gray.shape[::-1], None, None
            )
            
            self.camera_matrices[f'camera_{cam_id}'] = mtx
            self.camera_distortions[f'camera_{cam_id}'] = dist
            
        # Calibrate projectors (treated as inverse cameras)
        for proj_id in range(self.n_projectors):
            # Similar process but with projected patterns
            self.projector_matrices[f'projector_{proj_id}'] = self._calibrate_projector(
                calibration_images.get(f'projector_{proj_id}', []),
                pattern_size
            )
    
    def _calibrate_projector(self, projected_patterns, pattern_size):
        """
        Calibrate projector as inverse camera
        """
        # Implementation following Zhang & Huang method
        # Simplified version shown here
        projector_matrix = np.array([
            [800, 0, 640],
            [0, 800, 400],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return projector_matrix
    
    def photometric_calibration(self, projector_id, intensity_samples):
        """
        Perform gamma calibration for a projector
        
        Args:
            projector_id: ID of the projector
            intensity_samples: Dict with 'input' and 'measured' intensity arrays
        """
        def power_law(x, a, gamma):
            return a * np.power(x, gamma)
        
        # Fit power law model
        input_vals = intensity_samples['input']
        measured_vals = intensity_samples['measured']
        
        popt, _ = curve_fit(power_law, input_vals, measured_vals, 
                           p0=[1.0, 2.2], bounds=([0, 1], [10, 3]))
        
        a, gamma = popt
        self.gamma_values[f'projector_{projector_id}'] = gamma
        
        print(f"Projector {projector_id}: γ = {gamma:.4f}")
        return gamma
    
    def generate_phase_shifts(self, method='regular'):
        """
        Generate temporal phase shifts for pattern separation
        
        Args:
            method: 'regular' for evenly spaced or 'random' for random shifts
        """
        if method == 'regular':
            # Regular phase shifts as per Eq. (29) in paper
            phase_shifts = {}
            for p in range(self.n_projectors):
                omega_p = 2 * (p + 1) * np.pi / self.N
                shifts = omega_p * np.arange(self.N)
                phase_shifts[f'projector_{p}'] = shifts
        else:
            # Random phase shifts
            phase_shifts = {}
            for p in range(self.n_projectors):
                shifts = np.random.uniform(0, 2*np.pi, self.N)
                phase_shifts[f'projector_{p}'] = shifts
                
        return phase_shifts
    
    def create_sinusoidal_pattern(self, projector_id, phase_shift, 
                                 width=1280, height=800, frequency=21):
        """
        Create gamma-corrected sinusoidal fringe pattern
        
        Args:
            projector_id: ID of the projector
            phase_shift: Temporal phase shift value
            width, height: Pattern dimensions
            frequency: Spatial frequency of fringes
        """
        gamma = self.gamma_values.get(f'projector_{projector_id}', 2.2)
        
        # Create coordinate grid
        x = np.arange(width)
        y = np.arange(height)
        X, Y = np.meshgrid(x, y)
        
        # Generate sinusoidal pattern with gamma correction
        omega = 2 * np.pi * frequency / width
        pattern = 0.5 + 0.5 * np.cos(omega * X - phase_shift)
        
        # Apply gamma pre-correction
        pattern_corrected = np.power(pattern, 1.0 / gamma)
        
        # Convert to 8-bit image
        pattern_img = (pattern_corrected * 255).astype(np.uint8)
        
        return pattern_img
    
    def separate_projector_contributions(self, captured_frames):
        """
        Separate mixed patterns into individual projector contributions
        Using method from Section II-B of the paper
        
        Args:
            captured_frames: Array of N captured frames
        """
        N = len(captured_frames)
        n_pixels = captured_frames[0].size
        
        # Reshape for processing
        frames = np.array(captured_frames).reshape(N, -1)
        
        # Build Grammian matrix (simplified for regular phase shifts)
        phase_shifts = self.generate_phase_shifts('regular')
        
        # Create basis vectors
        V = []
        V.append(np.ones(N))  # Constant component
        
        for p in range(self.n_projectors):
            shifts = phase_shifts[f'projector_{p}']
            V.append(np.cos(shifts))
            V.append(np.sin(shifts))
        
        V = np.array(V).T  # Shape: (N, 2P+1)
        
        # Compute Grammian matrix
        G = V.T @ V
        
        # Solve for weights using least squares
        weights = []
        for pixel_idx in range(n_pixels):
            pixel_values = frames[:, pixel_idx]
            w = inv(G) @ (V.T @ pixel_values)
            weights.append(w)
        
        weights = np.array(weights).T
        
        # Extract components
        results = {
            'ambient': weights[0].reshape(captured_frames[0].shape)
        }
        
        for p in range(self.n_projectors):
            idx_cos = 1 + 2*p
            idx_sin = 1 + 2*p + 1
            
            # Amplitude
            amplitude = np.sqrt(weights[idx_cos]**2 + weights[idx_sin]**2)
            
            # Wrapped phase
            phase = np.arctan2(weights[idx_sin], weights[idx_cos])
            
            results[f'projector_{p}_amplitude'] = amplitude.reshape(captured_frames[0].shape)
            results[f'projector_{p}_phase'] = phase.reshape(captured_frames[0].shape)
        
        return results
    
    def triangulate_3d_points(self, projector_coords, camera_coords, 
                             proj_id, cam_id):
        """
        Triangulate 3D points from projector-camera correspondence
        
        Args:
            projector_coords: Decoded projector coordinates
            camera_coords: Camera pixel coordinates
            proj_id: Projector ID
            cam_id: Camera ID
        """
        P_cam = self.camera_matrices[f'camera_{cam_id}']
        P_proj = self.projector_matrices[f'projector_{proj_id}']
        
        # Simplified triangulation (actual implementation would use 
        # full extrinsic parameters)
        points_3d = cv2.triangulatePoints(P_cam, P_proj, 
                                         camera_coords.T, 
                                         projector_coords.T)
        
        # Convert to 3D coordinates
        points_3d = points_3d[:3] / points_3d[3]
        
        return points_3d.T

# Example usage
def main():
    # Initialize calibration system
    calibrator = MultiProjectorCalibration(n_projectors=3, n_cameras=6)
    
    # 1. Photometric calibration
    print("Performing photometric calibration...")
    for proj_id in range(3):
        # Simulate intensity measurements
        input_intensities = np.linspace(0, 1, 256)
        # Simulate gamma-distorted measurements
        true_gamma = 2.18 + 0.01 * proj_id
        measured = input_intensities ** true_gamma + np.random.normal(0, 0.01, 256)
        
        gamma = calibrator.photometric_calibration(
            proj_id, 
            {'input': input_intensities, 'measured': measured}
        )
    
    # 2. Generate phase-shifted patterns
    print("\nGenerating phase-shifted patterns...")
    phase_shifts = calibrator.generate_phase_shifts('regular')
    
    # 3. Create and project patterns
    patterns = []
    for frame_idx in range(calibrator.N):
        frame_patterns = []
        for proj_id in range(3):
            pattern = calibrator.create_sinusoidal_pattern(
                proj_id, 
                phase_shifts[f'projector_{proj_id}'][frame_idx]
            )
            frame_patterns.append(pattern)
        patterns.append(frame_patterns)
    
    # 4. Simulate capture and separation
    print("\nSimulating pattern capture and separation...")
    # In practice, these would be actual captured frames
    simulated_captures = np.random.rand(7, 800, 1280) * 255
    
    results = calibrator.separate_projector_contributions(simulated_captures)
    
    print(f"Separation complete. Results contain:")
    for key in results.keys():
        print(f"  - {key}")
    
    # 5. Visualize results
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, proj_id in enumerate(range(3)):
        axes[0, i].imshow(results[f'projector_{proj_id}_amplitude'], cmap='gray')
        axes[0, i].set_title(f'Projector {proj_id} Amplitude')
        axes[0, i].axis('off')
        
        axes[1, i].imshow(results[f'projector_{proj_id}_phase'], cmap='hsv')
        axes[1, i].set_title(f'Projector {proj_id} Phase')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

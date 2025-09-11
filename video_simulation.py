"""
Calibration Demo Video - Accurate Configuration
3 Projectors + 6 Cameras as per Petković et al., IEEE Access 2022
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle, FancyBboxPatch
import matplotlib.patches as mpatches

class AccurateCalibrationDemo:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.patch.set_facecolor('#f5f5f5')
        self.total_frames = 140  # 7 seconds at 20fps
        
        # Exact configuration from paper
        self.config = {
            'projectors': {
                'P1': {'model': 'Canon LV-WX310ST', 'gamma': 2.1725},
                'P2': {'model': 'Acer S1383WHne', 'gamma': 2.1849},
                'P3': {'model': 'Acer S1383WHne', 'gamma': 2.1812}
            },
            'cameras': {
                'C1-C4': 'PointGrey GS3-U3-23S6C-C + Fujinon HF12.5SA-1',
                'C5-C6': 'PointGrey GS3-U3-23S6C-C + Kowa LM8JCM'
            },
            'poles': [
                {'projector': 'P1', 'cameras': ['C1', 'C4']},
                {'projector': 'P2', 'cameras': ['C2', 'C5']},
                {'projector': 'P3', 'cameras': ['C3', 'C6']}
            ],
            'frequencies': [21, 31, 15],  # ω for each projector
            'N_frames': 7,  # 2P+1 where P=3
            'accuracy': 0.97  # mm RMS error
        }
        
    def animate(self, frame):
        self.fig.clear()
        
        if frame < 25:
            self.show_title_and_config(frame)
        elif frame < 55:
            self.show_hardware_setup(frame - 25)
        elif frame < 85:
            self.show_calibration_process(frame - 55)
        elif frame < 115:
            self.show_gamma_calibration(frame - 85)
        else:
            self.show_final_results(frame - 115)
    
    def show_title_and_config(self, frame):
        """Title with exact system configuration"""
        ax = self.fig.add_subplot(111)
        ax.axis('off')
        
        alpha = min(1.0, frame / 10)
        
        # Title
        ax.text(0.5, 0.75, 'Multi-Projector Structured Light Scanner',
               fontsize=22, weight='bold', ha='center', alpha=alpha,
               transform=ax.transAxes)
        
        ax.text(0.5, 0.68, 'Calibration Framework Demo',
               fontsize=16, ha='center', alpha=alpha*0.9,
               transform=ax.transAxes)
        
        # Configuration details
        if frame > 10:
            config_text = """System Configuration (from Petković et al., IEEE Access 2022):
            
- 3 Projectors:
  - P1: Canon LV-WX310ST
  - P2: Acer S1383WHne  
  - P3: Acer S1383WHne
  
- 6 Cameras:
  - C1-C4: PointGrey GS3-U3-23S6C-C (Fujinon lenses)
  - C5-C6: PointGrey GS3-U3-23S6C-C (Kowa lenses)
  
- Mounted on 3 vertical poles"""
            
            ax.text(0.5, 0.35, config_text, fontsize=11, ha='center',
                   alpha=alpha*0.7, transform=ax.transAxes,
                   family='monospace')
        
        # Note about data
        if frame > 20:
            ax.text(0.5, 0.05, 'Note: Using published calibration values for demonstration',
                   fontsize=10, ha='center', alpha=alpha*0.5,
                   transform=ax.transAxes, style='italic', color='gray')
    
    def show_hardware_setup(self, frame):
        """Show 3 poles with projectors and cameras"""
        gs = self.fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        self.fig.suptitle('Hardware Configuration: 3 Poles Setup', 
                         fontsize=16, weight='bold')
        
        # Draw each pole
        for pole_idx in range(3):
            ax = self.fig.add_subplot(gs[0, pole_idx])
            self.draw_pole_setup(ax, pole_idx, frame)
        
        # 3D visualization
        ax3d = self.fig.add_subplot(gs[1, :], projection='3d')
        self.draw_3d_configuration(ax3d, frame)
    
    def draw_pole_setup(self, ax, pole_idx, frame):
        """Draw individual pole configuration"""
        ax.clear()
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, 3)
        ax.axis('off')
        
        pole_config = self.config['poles'][pole_idx]
        
        # Draw pole
        ax.plot([0, 0], [0, 2.5], 'k-', linewidth=3)
        
        # Draw projector
        proj_y = 2.0
        ax.scatter(0, proj_y, s=300, c='red', marker='^')
        ax.text(0, proj_y + 0.3, pole_config['projector'], 
               ha='center', fontsize=10, weight='bold')
        
        # Draw cameras
        cam_positions = [1.2, 0.5] 
        for i, cam in enumerate(pole_config['cameras']):
            ax.scatter(0, cam_positions[i], s=200, c='blue', marker='o')
            ax.text(0.3, cam_positions[i], cam, fontsize=9)
        
        # Pole label
        ax.text(0, -0.2, f'Pole {pole_idx + 1}', ha='center', 
               fontsize=11, weight='bold')
        
        # Model info
        if frame > 10:
            proj_model = self.config['projectors'][f'P{pole_idx+1}']['model']
            ax.text(0, 2.8, proj_model, ha='center', fontsize=8, 
                   style='italic', color='gray')
    
    def draw_3d_configuration(self, ax, frame):
        """3D view of complete system"""
        ax.clear()
        
        # Central object
        u = np.linspace(0, 2*np.pi, 15)
        v = np.linspace(0, np.pi, 15)
        x = 0.5 * np.outer(np.cos(u), np.sin(v))
        y = 0.5 * np.outer(np.sin(u), np.sin(v))
        z = 0.5 * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, alpha=0.3, color='lightgray')
        
        # Place 3 poles around object
        for i in range(3):
            angle = i * 120 * np.pi / 180
            
            # Projector position
            px = 2.5 * np.cos(angle)
            py = 2.5 * np.sin(angle)
            pz = 1.0
            ax.scatter(px, py, pz, c='red', s=150, marker='^')
            ax.text(px, py, pz+0.3, f'P{i+1}', fontsize=9)
            
            # Two cameras per pole
            for j in range(2):
                cz = 0.3 if j == 0 else -0.3
                ax.scatter(px*0.9, py*0.9, cz, c='blue', s=100, marker='o')
        
        ax.set_xlim([-3, 3])
        ax.set_ylim([-3, 3])
        ax.set_zlim([-1, 2])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=frame*2)
        ax.set_title('Top View: 3 Projectors + 6 Cameras', fontsize=10)
    
    def show_calibration_process(self, frame):
        """Show all 6 cameras and 3 projectors"""
        gs = self.fig.add_gridspec(2, 6, hspace=0.3, wspace=0.2)
        self.fig.suptitle('Geometric Calibration: 6 Cameras + 3 Projectors', 
                        fontsize=16, weight='bold')
        
        # Top row - all 6 cameras
        for i in range(6):
            ax = self.fig.add_subplot(gs[0, i])
            self.show_corner_detection(ax, f'C{i+1}', frame)
            
        # Bottom row - 3 projectors (centered)
        for i in range(3):
            ax = self.fig.add_subplot(gs[1, i*2:(i*2)+2])
            self.show_corner_detection(ax, f'P{i+1}', frame, True)
        
    def show_gamma_calibration(self, frame):
        """Photometric calibration for 3 projectors"""
        gs = self.fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        self.fig.suptitle('Photometric Calibration: 3 Projectors', 
                         fontsize=16, weight='bold')
        
        # Show gamma curves for each projector
        for i in range(3):
            ax = self.fig.add_subplot(gs[0, i])
            proj_data = self.config['projectors'][f'P{i+1}']
            self.plot_gamma_curve(ax, proj_data['gamma'], 
                                proj_data['model'], frame)
            
            # Show fringe pattern
            ax2 = self.fig.add_subplot(gs[1, i])
            self.show_fringe_pattern(ax2, i, frame)
    
    def show_final_results(self, frame):
        """Final calibration results"""
        ax = self.fig.add_subplot(111)
        ax.axis('off')
        self.fig.suptitle('Calibration Complete: Ready for 3D Scanning', 
                         fontsize=16, weight='bold', color='green')
        
        results = f"""
System Parameters (3 Projectors + 6 Cameras):

Gamma Values:
- P1 (Canon):     γ = 2.1725
- P2 (Acer #1):   γ = 2.1849  
- P3 (Acer #2):   γ = 2.1812

Temporal Phase Shifting:
- Frames required: N = 2P + 1 = 7 (for P=3 projectors)
- Frequencies: ω₁ = 2π×21/W, ω₂ = 2π×31/W, ω₃ = 2π×15/W

Calibration Quality:
- Geometric reprojection error: < 0.5 pixels
- 3D reconstruction accuracy: 0.97 mm RMS
- Processing time: < 1 second per scan

All 3 projectors can operate simultaneously
Pattern separation achieved through temporal phase shifting
"""
        
        ax.text(0.5, 0.5, results, fontsize=11, ha='center', va='center',
               transform=ax.transAxes, family='monospace')
        
        # Add checkmark
        if frame > 10:
            ax.text(0.5, 0.9, '✓', fontsize=60, color='green', 
                   ha='center', transform=ax.transAxes, alpha=0.5)
    
    # Helper functions
    def draw_calibration_board(self, ax):
        ax.clear()
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 6)
        ax.set_aspect('equal')
        ax.axis('off')
        
        for i in range(6):
            for j in range(9):
                circle = Circle((j+0.5, i+0.5), 0.15,
                              color='white', ec='black', linewidth=1)
                ax.add_patch(circle)
    
    def show_corner_detection(self, ax, title, frame, is_projector=False):
        ax.clear()
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 6)
        ax.axis('off')
        
        detected = min(54, frame * 2)
        for idx in range(detected):
            i = idx // 9
            j = idx % 9
            marker = '^' if is_projector else '+'
            color = 'red' if is_projector else 'green'
            ax.plot(j+0.5, i+0.5, marker, color=color, markersize=8)
    
    def plot_gamma_curve(self, ax, gamma, model, frame):
        ax.clear()
        x = np.linspace(0, 1, 100)
        y = np.power(x, gamma)
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Linear')
        ax.plot(x, y, 'b-', linewidth=2, label=f'γ={gamma:.4f}')
        
        if frame > 10:
            x_meas = np.linspace(0.1, 0.9, 9)
            y_meas = np.power(x_meas, gamma) + np.random.normal(0, 0.005, 9)
            ax.scatter(x_meas, y_meas, c='red', s=15, alpha=0.7)
        
        ax.set_title(model, fontsize=9)
        ax.set_xlabel('Input', fontsize=8)
        ax.set_ylabel('Output', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='upper left')
    
    def show_fringe_pattern(self, ax, proj_id, frame):
        ax.clear()
        x = np.linspace(0, 4*np.pi, 200)
        freq = self.config['frequencies'][proj_id]
        phase = (frame % 7) * 2 * np.pi / 7
        y = 0.5 + 0.5 * np.sin(freq * x / 10 - phase)
        ax.plot(x, y, 'g-', linewidth=1.5)
        ax.set_ylim([0, 1])
        ax.set_title(f'Frame {(frame % 7) + 1}/7', fontsize=9)
        ax.axis('off')
    
    def create_video(self, filename='3proj_6cam_calibration.mp4'):
        print("Creating calibration video...")
        print("Configuration: 3 Projectors + 6 Cameras")
        print("Data source: Petković et al., IEEE Access 2022")
        
        anim = FuncAnimation(self.fig, self.animate, frames=self.total_frames,
                           interval=50, repeat=False)
        
        writer = FFMpegWriter(fps=20, bitrate=1200)
        anim.save(filename, writer=writer)
        
        print(f"✅ Video saved as '{filename}' (7 seconds)")
        plt.close()

# Run
if __name__ == "__main__":
    demo = AccurateCalibrationDemo()
    demo.create_video()

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import RectangleSelector
import tkinter as tk
from tkinter import filedialog, ttk, messagebox, scrolledtext
import os
import sys
import time
import json
import threading
from datetime import datetime
from scipy.fftpack import dct
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')


def analyze_selected_dct_block(block_8x8):
    """Анализирует выбранный блок 8x8 и возвращает результаты ДКП"""
    if block_8x8 is None or block_8x8.shape != (8, 8):
        return None
    
    # Вычисляем ДКП
    block_float = block_8x8.astype(float)
    dct_block = dct(dct(block_float, axis=0, norm='ortho'), axis=1, norm='ortho')
    
    # Зигзаг-сканирование
    zigzag_order = generate_zigzag_order()
    zigzag_coeffs = np.zeros(64, dtype=dct_block.dtype)
    
    for idx, order in enumerate(zigzag_order):
        i = order // 8
        j = order % 8
        zigzag_coeffs[idx] = dct_block[i, j]
    
    return {
        'dct_matrix': dct_block,
        'zigzag_coeffs': zigzag_coeffs,
        'dc_component': dct_block[0, 0],
        'ac_energy': np.sum(np.abs(dct_block[1:, 1:])),
        'total_energy': np.sum(np.abs(dct_block)),
        'block_data': block_8x8
    }

def create_dct_block_visualization(dct_results):
    """Создает визуализацию для выбранного блока ДКП"""
    if dct_results is None:
        return None
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Исходный блок
    axes[0, 0].imshow(dct_results['block_data'], cmap='gray')
    axes[0, 0].set_title('Исходный блок 8x8')
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('Y')
    
    # Добавляем значения пикселей
    for i in range(8):
        for j in range(8):
            val = dct_results['block_data'][i, j]
            color = 'white' if val < 128 else 'black'
            axes[0, 0].text(j, i, f'{int(val)}', 
                          ha='center', va='center', 
                          color=color, fontsize=6)
    
    # 2. Матрица ДКП
    dct_matrix = dct_results['dct_matrix']
    im1 = axes[0, 1].imshow(dct_matrix, cmap='RdBu_r',
                           vmin=-np.max(np.abs(dct_matrix)),
                           vmax=np.max(np.abs(dct_matrix)))
    axes[0, 1].set_title('Матрица ДКП коэффициентов')
    axes[0, 1].set_xlabel('Частота u')
    axes[0, 1].set_ylabel('Частота v')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Добавляем значения ДКП коэффициентов
    for i in range(8):
        for j in range(8):
            val = dct_matrix[i, j]
            color = 'white' if abs(val) > np.max(np.abs(dct_matrix)) * 0.5 else 'black'
            axes[0, 1].text(j, i, f'{val:.1f}', 
                          ha='center', va='center', 
                          color=color, fontsize=6)
    
    # 3. Тепловая карта абсолютных значений
    im2 = axes[0, 2].imshow(np.abs(dct_matrix), cmap='hot')
    axes[0, 2].set_title('Абсолютные значения ДКП')
    axes[0, 2].set_xlabel('Частота u')
    axes[0, 2].set_ylabel('Частота v')
    plt.colorbar(im2, ax=axes[0, 2])
    
    # 4. График зигзаг-сканирования
    zigzag_coeffs = dct_results['zigzag_coeffs']
    axes[1, 0].plot(np.arange(64), zigzag_coeffs, 'b-o', linewidth=1, markersize=3)
    axes[1, 0].set_title('Коэффициенты ДКП в зигзаг-порядке')
    axes[1, 0].set_xlabel('Позиция в зигзаг (0-63)')
    axes[1, 0].set_ylabel('Значение коэффициента')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Выделяем DC компонент
    axes[1, 0].axvline(x=0, color='r', linestyle='--', alpha=0.5, label='DC')
    axes[1, 0].legend()
    
    # 5. Распределение энергии по частотам
    freq_bands = {
        'DC (0,0)': np.abs(dct_matrix[0, 0]),
        'Низкие (1-10)': np.sum(np.abs(zigzag_coeffs[1:11])),
        'Средние (11-35)': np.sum(np.abs(zigzag_coeffs[11:36])),
        'Высокие (36-63)': np.sum(np.abs(zigzag_coeffs[36:]))
    }
    
    bands = list(freq_bands.keys())
    values = list(freq_bands.values())
    
    bars = axes[1, 1].bar(bands, values, color=['red', 'green', 'blue', 'purple'])
    axes[1, 1].set_title('Распределение энергии по частотным полосам')
    axes[1, 1].set_ylabel('Сумма |коэффициентов|')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # Добавляем значения на столбцы
    for bar, val in zip(bars, values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.1f}', ha='center', va='bottom')
    
    # 6. Гистограмма коэффициентов
    axes[1, 2].hist(dct_matrix.flatten(), bins=20, color='orange', alpha=0.7, edgecolor='black')
    axes[1, 2].set_title('Распределение значений ДКП коэффициентов')
    axes[1, 2].set_xlabel('Значение коэффициента')
    axes[1, 2].set_ylabel('Частота')
    axes[1, 2].grid(True, alpha=0.3)
    
    # Статистика
    stats_text = f"DC: {dct_matrix[0, 0]:.2f}\n"
    stats_text += f"Min: {np.min(dct_matrix):.2f}\n"
    stats_text += f"Max: {np.max(dct_matrix):.2f}\n"
    stats_text += f"Mean: {np.mean(dct_matrix):.2f}\n"
    stats_text += f"Std: {np.std(dct_matrix):.2f}"
    
    axes[1, 2].text(0.05, 0.95, stats_text, transform=axes[1, 2].transAxes,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig


def generate_zigzag_order():
    """Генерация порядка зигзаг-сканирования для матрицы 8x8"""
    zigzag = [
        0,  1,  5,  6,  14, 15, 27, 28,
        2,  4,  7,  13, 16, 26, 29, 42,
        3,  8,  12, 17, 25, 30, 41, 43,
        9,  11, 18, 24, 31, 40, 44, 53,
        10, 19, 23, 32, 39, 45, 52, 54,
        20, 22, 33, 38, 46, 51, 55, 60,
        21, 34, 37, 47, 50, 56, 59, 61,
        35, 36, 48, 49, 57, 58, 62, 63
    ]
    return np.array(zigzag)

def zigzag_scan(matrix_8x8):
    """Выполняет зигзаг-сканирование матрицы 8x8"""
    zigzag_order = generate_zigzag_order()
    
    scanned = np.zeros(64, dtype=matrix_8x8.dtype)
    for idx, order in enumerate(zigzag_order):
        i = order // 8
        j = order % 8
        scanned[idx] = matrix_8x8[i, j]
    
    return scanned

def analyze_dct_8x8_blocks(gray_image, max_blocks=100):
    """Анализирует ДКП 8x8 блоков по всему изображению"""
    rows, cols = gray_image.shape
    block_size = 8
    
    dct_blocks_abs_sum = np.zeros(64)
    all_zigzag_coeffs = []
    block_count = 0
    
    for i in range(0, rows - block_size, block_size):
        for j in range(0, cols - block_size, block_size):
            if block_count >= max_blocks:
                break
            
            block = gray_image[i:i+block_size, j:j+block_size].astype(float)
            dct_block = dct(dct(block, axis=0, norm='ortho'), axis=1, norm='ortho')
            
            zigzag_coeffs = zigzag_scan(dct_block)
            all_zigzag_coeffs.append(zigzag_coeffs)
            
            dct_blocks_abs_sum += np.abs(zigzag_coeffs)
            block_count += 1
        
        if block_count >= max_blocks:
            break
    
    all_zigzag_coeffs = np.array(all_zigzag_coeffs)
    
    return {
        'dct_blocks_abs_sum': dct_blocks_abs_sum,
        'all_zigzag_coeffs': all_zigzag_coeffs,
        'block_count': block_count,
        'cumsum_table': dct_blocks_abs_sum.reshape(8, 8)
    }

def get_example_dct_block(gray_image):
    """Получает пример ДКП блока 8x8 из центра изображения"""
    rows, cols = gray_image.shape
    block_size = 8
    
    center_i = max(0, min(rows // 2 - 4, rows - 8))
    center_j = max(0, min(cols // 2 - 4, cols - 8))
    
    example_block = gray_image[center_i:center_i+block_size, center_j:center_j+block_size].astype(float)
    example_dct = dct(dct(example_block, axis=0, norm='ortho'), axis=1, norm='ortho')
    
    return example_dct

def calculate_energy_distribution(dct_blocks_abs_sum):
    """Вычисляет распределение энергии по зигзаг-позициям"""
    total_energy = np.sum(dct_blocks_abs_sum)
    energy_percentage = (dct_blocks_abs_sum / total_energy) * 100
    cumulative_percentage = np.cumsum(energy_percentage)
    
    return {
        'total_energy': total_energy,
        'energy_percentage': energy_percentage,
        'cumulative_percentage': cumulative_percentage,
        'low_freq_energy_ratio': np.sum(dct_blocks_abs_sum[:11]) / total_energy,
        'mid_freq_energy_ratio': np.sum(dct_blocks_abs_sum[11:36]) / total_energy,
        'high_freq_energy_ratio': np.sum(dct_blocks_abs_sum[36:]) / total_energy
    }

def get_zigzag_visualization_path():
    """Возвращает координаты для визуализации зигзаг-пути"""
    zigzag_x = [0, 1, 0, 0, 1, 2, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 4, 5, 6, 7]
    zigzag_y = [0, 0, 1, 2, 1, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4]
    
    return np.array(zigzag_x), np.array(zigzag_y)

def get_threshold_positions(cumulative_percentage, thresholds=[80, 90, 95]):
    """Находит позиции, где достигаются пороговые значения энергии"""
    positions = {}
    for threshold in thresholds:
        idx = np.where(cumulative_percentage >= threshold)[0]
        if len(idx) > 0:
            positions[f'position_{threshold}_percent'] = idx[0]
        else:
            positions[f'position_{threshold}_percent'] = 63
    
    return positions

def analyze_dft_spectrum(gray_image):
    """Анализирует спектр ДПФ изображения"""
    rows, cols = gray_image.shape
    
    window = np.outer(np.hanning(rows), np.hanning(cols))
    img_windowed = gray_image * window
    
    dft = np.fft.fft2(img_windowed)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)
    
    return {
        'magnitude_spectrum': magnitude_spectrum,
        'dft_shift': dft_shift
    }

def analyze_high_frequency_components(dft_shift):
    """Анализирует высокочастотные компоненты ДПФ"""
    rows, cols = dft_shift.shape
    center_row, center_col = rows // 2, cols // 2
    
    mask = np.zeros((rows, cols), dtype=bool)
    mask[center_row-rows//4:center_row+rows//4, 
         center_col-cols//4:center_col+cols//4] = False
    mask = ~mask
    
    high_freq_energy = np.sum(np.abs(dft_shift[mask]))
    total_energy = np.sum(np.abs(dft_shift))
    hf_ratio = high_freq_energy / total_energy
    
    return {
        'hf_ratio': hf_ratio,
        'mask': mask,
        'high_freq_energy': high_freq_energy,
        'total_energy': total_energy
    }

def get_radial_profile(dft_shift):
    """Вычисляет радиальный профиль спектра ДПФ"""
    rows, cols = dft_shift.shape
    center_row, center_col = rows // 2, cols // 2
    max_radius = min(center_row, center_col)
    
    y, x = np.indices((rows, cols))
    r = np.sqrt((x - center_col)**2 + (y - center_row)**2)
    r = r.astype(int)
    
    radial_profile = ndimage.mean(np.abs(dft_shift), labels=r, 
                                 index=np.arange(0, max_radius))
    
    return radial_profile

def analyze_ac_coefficients_distribution(gray_image, max_blocks=500):
    """Анализирует распределение AC коэффициентов ДКП"""
    rows, cols = gray_image.shape
    block_size = 8
    
    dct_coeffs = []
    block_count = 0
    
    for i in range(0, rows - block_size, block_size):
        for j in range(0, cols - block_size, block_size):
            if block_count >= max_blocks:
                break
            
            block = gray_image[i:i+block_size, j:j+block_size].astype(float)
            dct_block = dct(dct(block, axis=0, norm='ortho'), axis=1, norm='ortho')
            dct_coeffs.extend(dct_block.flatten())
            
            block_count += 1
        
        if block_count >= max_blocks:
            break
    
    dct_coeffs = np.array(dct_coeffs)
    ac_coeffs = dct_coeffs[np.abs(dct_coeffs) > 1]
    
    return {
        'ac_coeffs': ac_coeffs,
        'dct_std': np.std(ac_coeffs) if len(ac_coeffs) > 0 else 0,
        'block_count': block_count
    }

def create_dct_visualization_data(gray_image):
    """Создает все данные для визуализации анализа ДКП"""
    dct_data = analyze_dct_8x8_blocks(gray_image)
    example_dct = get_example_dct_block(gray_image)
    energy_data = calculate_energy_distribution(dct_data['dct_blocks_abs_sum'])
    threshold_positions = get_threshold_positions(energy_data['cumulative_percentage'])
    
    visualization_data = {
        'dct_data': dct_data,
        'example_dct': example_dct,
        'energy_data': energy_data,
        'threshold_positions': threshold_positions,
        'zigzag_path': get_zigzag_visualization_path()
    }
    
    return visualization_data

def create_dft_visualization_data(gray_image):
    """Создает все данные для визуализации анализа ДПФ"""
    dft_data = analyze_dft_spectrum(gray_image)
    hf_data = analyze_high_frequency_components(dft_data['dft_shift'])
    radial_profile = get_radial_profile(dft_data['dft_shift'])
    ac_data = analyze_ac_coefficients_distribution(gray_image)
    
    visualization_data = {
        'dft_data': dft_data,
        'hf_data': hf_data,
        'radial_profile': radial_profile,
        'ac_data': ac_data
    }
    
    return visualization_data

def get_combined_frequency_analysis(gray_image):
    """Комбинированный анализ частотной области (ДПФ и ДКП)"""
    dct_viz_data = create_dct_visualization_data(gray_image)
    dft_viz_data = create_dft_visualization_data(gray_image)
    
    combined_results = {
        'dct_analysis': {
            'total_energy': dct_viz_data['energy_data']['total_energy'],
            'low_freq_ratio': dct_viz_data['energy_data']['low_freq_energy_ratio'],
            'mid_freq_ratio': dct_viz_data['energy_data']['mid_freq_energy_ratio'],
            'high_freq_ratio': dct_viz_data['energy_data']['high_freq_energy_ratio'],
            'positions_80_percent': dct_viz_data['threshold_positions'].get('position_80_percent', 63),
            'positions_90_percent': dct_viz_data['threshold_positions'].get('position_90_percent', 63),
            'positions_95_percent': dct_viz_data['threshold_positions'].get('position_95_percent', 63),
            'block_count': dct_viz_data['dct_data']['block_count'],
            'cumsum_table': dct_viz_data['dct_data']['cumsum_table']
        },
        'dft_analysis': {
            'hf_ratio': dft_viz_data['hf_data']['hf_ratio'],
            'dct_std': dft_viz_data['ac_data']['dct_std'],
            'magnitude_spectrum': dft_viz_data['dft_data']['magnitude_spectrum'],
            'radial_profile': dft_viz_data['radial_profile']
        }
    }
    
    return combined_results

def assess_stego_suitability_from_frequency(combined_results):
    """Оценивает пригодность для стеганографии на основе частотного анализа"""
    dct = combined_results['dct_analysis']
    dft = combined_results['dft_analysis']
    
    criteria = {
        'dct_high_freq_energy': dct['high_freq_ratio'] > 0.1,
        'dct_mid_freq_energy': dct['mid_freq_ratio'] > 0.3,  # было 'mid_freq_energy'
        'dft_high_freq_ratio': dft['hf_ratio'] > 0.2,
        'energy_concentration': dct['positions_80_percent'] > 20,
        'dct_variability': dft['dct_std'] > 5.0
    }
    
    score = sum(criteria.values())
    max_score = len(criteria)
    
    suitability = "ХОРОШАЯ" if score >= 4 else "УДОВЛЕТВОРИТЕЛЬНАЯ" if score >= 3 else "ПЛОХАЯ"
    assessment = {
        'score': score,
        'max_score': max_score,
        'suitability': suitability,
        'criteria': criteria,
        'recommendations': [
            "Используйте средние частоты (позиции 10-35) для адаптивного встраивания" if dct['mid_freq_ratio'] > 0.3 else "Изображение имеет мало энергии в средних частотах",
            "Высокие частоты подходят для стего" if dct['high_freq_ratio'] > 0.15 else "Мало энергии в высоких частотах",
            f"80% энергии сосредоточено в первых {dct['positions_80_percent']} коэффициентах"
        ]
    }
    
    return assessment

class BlockSelector:
    """Класс для выбора блока 8x8 на изображении"""
    
    def __init__(self, ax, image, on_select_callback):
        self.ax = ax
        self.image = image
        self.on_select_callback = on_select_callback
        self.rect = None
        self.selected_block = None
        self.rect_selector = None
        
        # Отображаем изображение
        self.im = ax.imshow(image, cmap='gray')
        ax.set_title('Выберите блок 8x8 (клик и перетаскивание)')
        ax.set_xlabel('X координата')
        ax.set_ylabel('Y координата')
        
        # Добавляем перекрестие для точного выбора
        self.crosshair_v = ax.axvline(0, color='red', alpha=0.5, linewidth=0.5)
        self.crosshair_h = ax.axhline(0, color='red', alpha=0.5, linewidth=0.5)
        
        # Создаем селектор прямоугольника
        self.rect_selector = RectangleSelector(
            ax, self.on_select,
            useblit=True,
            button=[1],  # Левая кнопка мыши
            minspanx=8, minspany=8,  # Минимальный размер 8x8
            spancoords='pixels',
            interactive=True,
            rectprops=dict(facecolor='red', edgecolor='yellow', 
                          alpha=0.3, linewidth=2)
        )
        
        # Подключаем события мыши
        self.cid_motion = ax.figure.canvas.mpl_connect(
            'motion_notify_event', self.on_mouse_move
        )
        
    def on_select(self, eclick, erelease):
        """Обработчик выбора прямоугольника"""
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        
        # Ограничиваем размер блока 8x8
        width = abs(x2 - x1)
        height = abs(y2 - y1)
        
        # Если блок меньше 8x8, расширяем до 8x8
        if width < 8:
            x2 = x1 + 8 if x2 > x1 else x1 - 8
        if height < 8:
            y2 = y1 + 8 if y2 > y1 else y1 - 8
        
        # Ограничиваем в пределах изображения
        x1 = max(0, min(x1, self.image.shape[1] - 8))
        y1 = max(0, min(y1, self.image.shape[0] - 8))
        x2 = x1 + 8
        y2 = y1 + 8
        
        # Выделяем блок
        self.selected_block = self.image[y1:y2, x1:x2]
        
        # Вызываем callback с координатами и блоком
        if self.on_select_callback:
            self.on_select_callback(x1, y1, self.selected_block)
    
    def on_mouse_move(self, event):
        """Обновление перекрестия при движении мыши"""
        if event.inaxes == self.ax:
            self.crosshair_v.set_xdata([event.xdata])
            self.crosshair_h.set_ydata([event.ydata])
            self.ax.figure.canvas.draw_idle()

class AdvancedImageAnalyzerWithLoading:
    def __init__(self, root):
        self.root = root
        self.root.title("Продвинутый анализатор изображений для стеганографии")
        self.root.geometry("1500x950")
        
        self.image_path = None
        self.img = None
        self.gray = None
        
        # Для выбора блока
        self.selected_block_coords = None
        self.selected_block_data = None
        self.selected_dct_results = None
        
        # Настройки логирования
        self.log_iteration = 0
        self.max_log_files = 3
        self.log_dir = "analysis_logs"
        self.setup_logging()
        
        # Переменные для хранения результатов
        self.analysis_results = {}
        
        # Флаг отмены анализа
        self.cancel_analysis = False
        
        self.setup_ui()
    
    def setup_logging(self):
        """Настройка системы логирования"""
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        
        self.determine_log_iteration()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(self.log_dir, f"analysis_{timestamp}_iter_{self.log_iteration}.log")
        self.json_file = os.path.join(self.log_dir, f"results_{timestamp}_iter_{self.log_iteration}.json")
        
        self.cleanup_old_logs()
        
        self.log("=" * 60)
        self.log("НАЧАЛО НОВОЙ СЕССИИ АНАЛИЗА")
        self.log(f"Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"Итерация лога: {self.log_iteration}")
        self.log(f"Файл лога: {self.log_file}")
        self.log("=" * 60)
    
    def determine_log_iteration(self):
        """Определяет текущую итерацию лога"""
        log_files = []
        if os.path.exists(self.log_dir):
            for file in os.listdir(self.log_dir):
                if file.startswith("analysis_") and file.endswith(".log"):
                    parts = file.split('_')
                    if len(parts) >= 4:
                        try:
                            iteration = int(parts[-1].replace('.log', '').replace('iter_', ''))
                            log_files.append((file, iteration))
                        except:
                            pass
        
        if log_files:
            max_iter = max([iteration for _, iteration in log_files])
            self.log_iteration = (max_iter % self.max_log_files) + 1
        else:
            self.log_iteration = 1
    
    def cleanup_old_logs(self):
        """Удаляет старые логи при превышении лимита"""
        try:
            all_logs = []
            if os.path.exists(self.log_dir):
                for file in os.listdir(self.log_dir):
                    if file.startswith("analysis_") and file.endswith(".log"):
                        filepath = os.path.join(self.log_dir, file)
                        mod_time = os.path.getmtime(filepath)
                        all_logs.append((filepath, mod_time))
            
            if len(all_logs) > self.max_log_files:
                all_logs.sort(key=lambda x: x[1])
                
                files_to_delete = len(all_logs) - self.max_log_files
                for i in range(files_to_delete):
                    filepath = all_logs[i][0]
                    try:
                        os.remove(filepath)
                        json_file = filepath.replace('analysis_', 'results_').replace('.log', '.json')
                        if os.path.exists(json_file):
                            os.remove(json_file)
                        self.log(f"Удален старый лог-файл: {os.path.basename(filepath)}")
                    except Exception as e:
                        self.log(f"Ошибка при удалении файла {filepath}: {str(e)}", level="ERROR")
        
        except Exception as e:
            self.log(f"Ошибка при очистке логов: {str(e)}", level="ERROR")
    
    def log(self, message, level="INFO"):
        """Записывает сообщение в лог и выводит в интерфейс"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] [{level}] {message}"
        
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_message + '\n')
        except Exception as e:
            print(f"Ошибка записи в лог-файл: {str(e)}")
        
        if hasattr(self, 'log_text'):
            self.log_text.insert(tk.END, log_message + '\n')
            self.log_text.see(tk.END)
        
        print(log_message)
    
    def save_results_json(self):
        """Сохраняет результаты анализа в JSON файл"""
        try:
            results_data = {
                'timestamp': datetime.now().isoformat(),
                'iteration': self.log_iteration,
                'image_info': {
                    'path': self.image_path,
                    'filename': os.path.basename(self.image_path) if self.image_path else None,
                    'size': self.img.shape if self.img is not None else None,
                    'file_size': os.path.getsize(self.image_path) if self.image_path and os.path.exists(self.image_path) else None
                },
                'analysis_results': self.analysis_results,
                'steganalysis_evaluation': self.get_evaluation_summary()
            }
            
            with open(self.json_file, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)
            
            self.log(f"Результаты сохранены в JSON файл: {self.json_file}")
        
        except Exception as e:
            self.log(f"Ошибка при сохранении JSON: {str(e)}", level="ERROR")
    
    def get_evaluation_summary(self):
        """Получает сводку оценки для сохранения в JSON"""
        if not hasattr(self, 'final_score_percent'):
            return {}
        
        return {
            'final_score_percent': self.final_score_percent,
            'total_score': self.total_score,
            'max_score': self.max_score,
            'suitability': getattr(self, 'suitability', 'Не оценено'),
            'recommendation': getattr(self, 'recommendation', 'Не оценено')
        }
    
    def init_block_selection_ui(self):
        """Инициализация UI для выбора блока 8x8"""
        # Основной контейнер
        main_container = ttk.Frame(self.block_select_frame)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Левая панель - управление
        left_panel = ttk.Frame(main_container, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)
        
        # Правая панель - графики
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # ========== ЛЕВАЯ ПАНЕЛЬ - УПРАВЛЕНИЕ ==========
        
        title = ttk.Label(left_panel, text="Выбор блока 8x8", 
                         font=('Arial', 12, 'bold'))
        title.pack(pady=(0, 15))
        
        # Инструкция
        instruction = tk.Text(left_panel, height=8, width=35,
                            font=('Arial', 9), wrap=tk.WORD)
        instruction.pack(pady=(0, 15))
        instruction.insert(tk.END, "ИНСТРУКЦИЯ:\n\n")
        instruction.insert(tk.END, "1. Загрузите изображение\n")
        instruction.insert(tk.END, "2. Перейдите на эту вкладку\n")
        instruction.insert(tk.END, "3. Выберите блок 8x8 на изображении\n")
        instruction.insert(tk.END, "   (клик и перетаскивание мыши)\n")
        instruction.insert(tk.END, "4. Нажмите 'Анализировать блок'\n")
        instruction.insert(tk.END, "5. Результаты появятся справа")
        instruction.config(state='disabled')
        
        # Кнопки управления
        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.btn_analyze_block = ttk.Button(btn_frame, text="🔍 Анализировать блок",
                                          command=self.analyze_selected_block,
                                          state='disabled')
        self.btn_analyze_block.pack(fill=tk.X)
        
        self.btn_reset_block = ttk.Button(btn_frame, text="🔄 Сбросить выбор",
                                        command=self.reset_block_selection,
                                        state='disabled')
        self.btn_reset_block.pack(fill=tk.X, pady=(5, 0))
        
        # Координаты выбранного блока
        coords_frame = ttk.LabelFrame(left_panel, text="Координаты блока", padding=10)
        coords_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.coords_text = tk.Text(coords_frame, height=4, width=30,
                                  font=('Courier', 9), wrap=tk.WORD)
        self.coords_text.pack(fill=tk.X)
        self.coords_text.insert(tk.END, "Блок не выбран")
        self.coords_text.config(state='disabled')
        
        # Ручной ввод координат
        manual_frame = ttk.LabelFrame(left_panel, text="Ручной ввод координат", padding=10)
        manual_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(manual_frame, text="X:").grid(row=0, column=0, padx=(0, 5))
        self.x_entry = ttk.Entry(manual_frame, width=8)
        self.x_entry.grid(row=0, column=1, padx=(0, 10))
        
        ttk.Label(manual_frame, text="Y:").grid(row=0, column=2, padx=(0, 5))
        self.y_entry = ttk.Entry(manual_frame, width=8)
        self.y_entry.grid(row=0, column=3)
        
        ttk.Button(manual_frame, text="Выбрать",
                  command=self.select_block_manual).grid(row=1, column=0, columnspan=4, pady=(5, 0))
        
        # Таблица значений блока
        values_frame = ttk.LabelFrame(left_panel, text="Значения пикселей", padding=10)
        values_frame.pack(fill=tk.X)
        
        # Создаем текстовое поле с моноширинным шрифтом для таблицы
        self.block_values_text = scrolledtext.ScrolledText(values_frame, 
                                                         height=15, width=35,
                                                         font=('Courier', 8),
                                                         wrap=tk.NONE)
        self.block_values_text.pack(fill=tk.BOTH, expand=True)
        self.block_values_text.insert(tk.END, "Загрузите блок для отображения значений")
        self.block_values_text.config(state='disabled')
        
        # ========== ПРАВАЯ ПАНЕЛЬ - ГРАФИКИ ==========
        
        # Создаем вкладки для графиков
        self.block_notebook = ttk.Notebook(right_panel)
        self.block_notebook.pack(fill=tk.BOTH, expand=True)
        
        # Вкладка 1: Выбор блока
        self.block_select_plot_frame = ttk.Frame(self.block_notebook)
        self.block_notebook.add(self.block_select_plot_frame, text="Выбор блока")
        
        # Вкладка 2: Анализ ДКП
        self.block_analysis_frame = ttk.Frame(self.block_notebook)
        self.block_notebook.add(self.block_analysis_frame, text="Анализ ДКП")
        
        # Вкладка 3: Таблица коэффициентов
        self.block_table_frame = ttk.Frame(self.block_notebook)
        self.block_notebook.add(self.block_table_frame, text="Таблица коэффициентов")
        
        # Инициализируем графики
        self.init_block_selection_plot()
    
    def init_block_selection_plot(self):
        """Инициализация графика для выбора блока"""
        self.fig_block_select, self.ax_block_select = plt.subplots(figsize=(10, 8))
        self.canvas_block_select = FigureCanvasTkAgg(self.fig_block_select, 
                                                   master=self.block_select_plot_frame)
        self.canvas_block_select.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Отображаем placeholder
        self.ax_block_select.text(0.5, 0.5, 'Загрузите изображение и выберите блок',
                                 horizontalalignment='center', verticalalignment='center',
                                 transform=self.ax_block_select.transAxes, fontsize=12)
        self.ax_block_select.axis('off')
        self.canvas_block_select.draw()
        
        self.block_selector = None
    
    def on_image_loaded(self):
        """Вызывается после успешной загрузки изображения"""
        # Существующий код...
        self.btn_analyze.config(state='normal')
        self.update_file_info()
        self.btn_cancel.config(state='disabled')
        self.btn_load.config(state='normal')
        self.log("Изображение готово к анализу.")
        
        # НОВОЕ: активируем кнопки выбора блока
        self.btn_analyze_block.config(state='normal')
        self.btn_reset_block.config(state='normal')
        
        # Инициализируем выбор блока на изображении
        self.init_block_selection()
    
    def init_block_selection(self):
        """Инициализирует выбор блока на загруженном изображении"""
        if self.gray is None:
            return
        
        # Очищаем предыдущий график
        self.ax_block_select.clear()
        
        # Создаем селектор блока
        self.block_selector = BlockSelector(
            self.ax_block_select, self.gray, self.on_block_selected
        )
        
        self.ax_block_select.set_title('Выберите блок 8x8 (клик и перетаскивание)')
        self.ax_block_select.set_xlabel('X координата')
        self.ax_block_select.set_ylabel('Y координата')
        
        self.canvas_block_select.draw()
        self.log("Готов к выбору блока 8x8. Используйте мышь для выделения области.")
    
    def on_block_selected(self, x, y, block):
        """Callback при выборе блока"""
        self.selected_block_coords = (x, y)
        self.selected_block_data = block
        
        # Обновляем информацию о координатах
        self.coords_text.config(state='normal')
        self.coords_text.delete(1.0, tk.END)
        self.coords_text.insert(tk.END, f"Координаты: X={x}, Y={y}\n")
        self.coords_text.insert(tk.END, f"Размер: 8x8 пикселей\n")
        self.coords_text.insert(tk.END, f"Диапазон значений: {np.min(block)}-{np.max(block)}")
        self.coords_text.config(state='disabled')
        
        # Обновляем таблицу значений
        self.update_block_values_table(block)
        
        self.log(f"Выбран блок 8x8 по координатам: X={x}, Y={y}")
    
    def update_block_values_table(self, block):
        """Обновляет таблицу значений пикселей блока"""
        if block is None:
            return
        
        self.block_values_text.config(state='normal')
        self.block_values_text.delete(1.0, tk.END)
        
        # Заголовок
        self.block_values_text.insert(tk.END, "   " + " ".join([f"{i:>4}" for i in range(8)]) + "\n")
        self.block_values_text.insert(tk.END, "  " + "-" * 41 + "\n")
        
        # Значения пикселей
        for i in range(8):
            row_text = f"{i:2}|"
            for j in range(8):
                row_text += f"{int(block[i, j]):>4} "
            self.block_values_text.insert(tk.END, row_text + "\n")
        
        # Статистика
        self.block_values_text.insert(tk.END, "\nСтатистика:\n")
        self.block_values_text.insert(tk.END, f"  Среднее: {np.mean(block):.1f}\n")
        self.block_values_text.insert(tk.END, f"  Стандартное отклонение: {np.std(block):.1f}\n")
        self.block_values_text.insert(tk.END, f"  Минимум: {np.min(block)}\n")
        self.block_values_text.insert(tk.END, f"  Максимум: {np.max(block)}\n")
        
        self.block_values_text.config(state='disabled')
    
    def analyze_selected_block(self):
        """Анализирует выбранный блок"""
        if self.selected_block_data is None:
            messagebox.showwarning("Блок не выбран", "Сначала выберите блок 8x8 на изображении.")
            return
        
        self.log("Начало анализа выбранного блока 8x8...")
        
        # Анализируем ДКП блока
        self.selected_dct_results = analyze_selected_dct_block(self.selected_block_data)
        
        if self.selected_dct_results is None:
            messagebox.showerror("Ошибка", "Не удалось проанализировать блок.")
            return
        
        # Создаем визуализацию
        dct_fig = create_dct_block_visualization(self.selected_dct_results)
        
        if dct_fig:
            # Очищаем предыдущие графики
            for widget in self.block_analysis_frame.winfo_children():
                widget.destroy()
            
            # Отображаем новый график
            canvas = FigureCanvasTkAgg(dct_fig, master=self.block_analysis_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
            # Обновляем таблицу коэффициентов
            self.update_dct_coefficients_table()
            
            self.log("Анализ блока 8x8 завершен успешно.")
            self.block_notebook.select(1)  # Переходим на вкладку анализа
    
    def update_dct_coefficients_table(self):
        """Обновляет таблицу коэффициентов ДКП"""
        if self.selected_dct_results is None:
            return
        
        dct_matrix = self.selected_dct_results['dct_matrix']
        
        # Очищаем предыдущую таблицу
        for widget in self.block_table_frame.winfo_children():
            widget.destroy()
        
        # Создаем текстовое поле для таблицы
        text_widget = scrolledtext.ScrolledText(self.block_table_frame,
                                              font=('Courier', 9),
                                              wrap=tk.NONE)
        text_widget.pack(fill=tk.BOTH, expand=True)
        
        # Заголовок
        text_widget.insert(tk.END, "Матрица коэффициентов ДКП 8x8:\n")
        text_widget.insert(tk.END, "=" * 70 + "\n\n")
        
        # Коэффициенты ДКП
        text_widget.insert(tk.END, "   " + " ".join([f"{i:>8}" for i in range(8)]) + "\n")
        text_widget.insert(tk.END, "  " + "-" * 73 + "\n")
        
        for i in range(8):
            row_text = f"{i:2}|"
            for j in range(8):
                row_text += f"{dct_matrix[i, j]:>8.2f} "
            text_widget.insert(tk.END, row_text + "\n")
        
        # Зигзаг-сканирование
        zigzag = self.selected_dct_results['zigzag_coeffs']
        text_widget.insert(tk.END, "\n" + "=" * 70 + "\n")
        text_widget.insert(tk.END, "Коэффициенты в порядке зигзаг-сканирования:\n")
        text_widget.insert(tk.END, "-" * 70 + "\n")
        
        for i in range(0, 64, 8):
            row_text = f"{i:2}-{i+7:2}: "
            row_text += " ".join([f"{zigzag[i+j]:>7.2f}" for j in range(8)])
            text_widget.insert(tk.END, row_text + "\n")
        
        # Статистика
        text_widget.insert(tk.END, "\n" + "=" * 70 + "\n")
        text_widget.insert(tk.END, "Статистика коэффициентов ДКП:\n")
        text_widget.insert(tk.END, "-" * 70 + "\n")
        text_widget.insert(tk.END, f"DC компонент (0,0): {dct_matrix[0, 0]:.2f}\n")
        text_widget.insert(tk.END, f"Сумма AC коэффициентов: {np.sum(np.abs(dct_matrix[1:, 1:])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в низких частотах: {np.sum(np.abs(zigzag[1:11])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в средних частотах: {np.sum(np.abs(zigzag[11:36])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в высоких частотах: {np.sum(np.abs(zigzag[36:])):.2f}\n")
        
        text_widget.config(state='disabled')
    
    def select_block_manual(self):
        """Выбор блока по ручному вводу координат"""
        try:
            x = int(self.x_entry.get())
            y = int(self.y_entry.get())
            
            if self.gray is None:
                messagebox.showerror("Ошибка", "Изображение не загружено.")
                return
            
            # Проверяем границы
            if x < 0 or y < 0 or x + 8 > self.gray.shape[1] or y + 8 > self.gray.shape[0]:
                messagebox.showerror("Ошибка", "Координаты выходят за границы изображения.")
                return
            
            # Выбираем блок
            block = self.gray[y:y+8, x:x+8]
            self.on_block_selected(x, y, block)
            
            # Обновляем визуальное выделение
            if self.block_selector and hasattr(self.block_selector, 'rect_selector'):
                self.block_selector.rect_selector.extents = (x, x+8, y, y+8)
                self.ax_block_select.figure.canvas.draw_idle()
            
            self.log(f"Блок выбран по координатам: X={x}, Y={y} (ручной ввод)")
            
        except ValueError:
            messagebox.showerror("Ошибка", "Введите корректные числовые координаты.")
    
    def reset_block_selection(self):
        """Сброс выбора блока"""
        self.selected_block_coords = None
        self.selected_block_data = None
        self.selected_dct_results = None
        
        # Сбрасываем координаты
        self.coords_text.config(state='normal')
        self.coords_text.delete(1.0, tk.END)
        self.coords_text.insert(tk.END, "Блок не выбран")
        self.coords_text.config(state='disabled')
        
        # Сбрасываем таблицу значений
        self.block_values_text.config(state='normal')
        self.block_values_text.delete(1.0, tk.END)
        self.block_values_text.insert(tk.END, "Загрузите блок для отображения значений")
        self.block_values_text.config(state='disabled')
        
        # Сбрасываем визуальное выделение
        if self.block_selector and hasattr(self.block_selector, 'rect_selector'):
            self.block_selector.rect_selector.extents = (0, 0, 0, 0)
            self.ax_block_select.figure.canvas.draw_idle()
        
        self.log("Выбор блока сброшен.")

    def setup_ui(self):
        # Настройка стиля
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'))
        style.configure('Header.TLabel', font=('Arial', 11, 'bold'))
        
        # Основной контейнер
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Левая панель - управление и информация
        left_panel = ttk.Frame(main_container, width=350)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)
        
        # Центральная панель - лог
        center_panel = ttk.Frame(main_container, width=300)
        center_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        center_panel.pack_propagate(False)
        
        # Правая панель - графики
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # ========== ЛЕВАЯ ПАНЕЛЬ ==========
        
        # Заголовок
        title_label = ttk.Label(left_panel, text="Анализатор изображений", 
                               style='Title.TLabel')
        title_label.pack(pady=(0, 20))
        
        # Кнопки управления
        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.btn_load = ttk.Button(btn_frame, text="📁 Загрузить изображение", 
                                  command=self.start_loading_thread, width=25)
        self.btn_load.pack(side=tk.LEFT)
        
        self.btn_analyze = ttk.Button(btn_frame, text="🔍 Анализировать", 
                                     command=self.start_analysis_thread, width=15, state='disabled')
        self.btn_analyze.pack(side=tk.RIGHT)
        
        # Кнопка отмены
        self.btn_cancel = ttk.Button(left_panel, text="⏹ Отменить операцию", 
                                    command=self.cancel_current_operation, state='disabled')
        self.btn_cancel.pack(pady=(0, 10))
        
        # Индикатор загрузки
        self.loading_frame = ttk.LabelFrame(left_panel, text="Прогресс", padding=10)
        self.loading_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Основной прогресс-бар
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.loading_frame, variable=self.progress_var, 
                                           maximum=100, length=300, mode='determinate')
        self.progress_bar.pack(pady=(0, 5))
        
        # Текстовый индикатор прогресса
        self.progress_label = ttk.Label(self.loading_frame, text="Готов к работе", font=('Arial', 9))
        self.progress_label.pack()
        
        # Подпрогресс-бар для детальных операций
        self.subprogress_var = tk.DoubleVar()
        self.subprogress_bar = ttk.Progressbar(self.loading_frame, variable=self.subprogress_var, 
                                              maximum=100, length=300, mode='determinate')
        self.subprogress_bar.pack(pady=(5, 0))
        
        # Время выполнения
        self.time_label = ttk.Label(self.loading_frame, text="Время: --:--", font=('Arial', 8))
        self.time_label.pack(pady=(5, 0))
        
        # Информация о файле
        info_frame = ttk.LabelFrame(left_panel, text="Информация о файле", padding=10)
        info_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.file_info_text = tk.Text(info_frame, height=8, width=40, 
                                      font=('Courier', 9), wrap=tk.WORD)
        self.file_info_text.pack(fill=tk.X)
        
        # Статистика
        stats_frame = ttk.LabelFrame(left_panel, text="Статистика изображения", padding=10)
        stats_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.stats_text = tk.Text(stats_frame, height=12, width=40, 
                                 font=('Courier', 9), wrap=tk.WORD)
        self.stats_text.pack(fill=tk.X)
        
        # ========== ЦЕНТРАЛЬНАЯ ПАНЕЛЬ (ЛОГ) ==========
        
        # Заголовок лога
        log_title = ttk.Label(center_panel, text="Лог анализа", style='Title.TLabel')
        log_title.pack(pady=(0, 10))
        
        # Кнопки управления логом
        log_btn_frame = ttk.Frame(center_panel)
        log_btn_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.btn_clear_log = ttk.Button(log_btn_frame, text="Очистить лог", 
                                       command=self.clear_log_display, width=12)
        self.btn_clear_log.pack(side=tk.LEFT, padx=(0, 5))
        
        self.btn_open_log = ttk.Button(log_btn_frame, text="Открыть лог", 
                                      command=self.open_log_file, width=12)
        self.btn_open_log.pack(side=tk.RIGHT)
        
        # Текстовое поле для лога
        log_container = ttk.LabelFrame(center_panel, text="Журнал операций", padding=10)
        log_container.pack(fill=tk.BOTH, expand=True)
        
        self.log_text = scrolledtext.ScrolledText(log_container, height=30, width=35,
                                                 font=('Courier', 8), wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        # Инициализируем лог в интерфейсе
        self.log("Интерфейс инициализирован. Готов к работе.")
        
        # ========== ПРАВАЯ ПАНЕЛЬ ==========
        
        # Создание вкладок для разных типов анализа
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Вкладка 1: Пространственный анализ
        self.spatial_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.spatial_frame, text="Пространственный анализ")
        
        # Вкладка 2: Частотный анализ
        self.freq_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.freq_frame, text="Частотный анализ")
        
        # Вкладка 3: Энтропия и текстура
        self.texture_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.texture_frame, text="Текстура и энтропия")
        
        # Вкладка 4: Оценка для стеганографии
        self.evaluation_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.evaluation_frame, text="Оценка стеганографии")
        
        # НОВАЯ ВКЛАДКА 5: Выбор блока 8x8
        self.block_select_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.block_select_frame, text="Выбор блока 8x8")
        
        # Инициализация графиков
        self.init_spatial_plots()
        self.init_frequency_plots()
        self.init_texture_plots()
        self.init_evaluation_display()
        self.init_block_selection_ui()
        
        # Переменные для отслеживания времени
        self.start_time = None
        self.timer_running = False

    
    def init_evaluation_display(self):
        """Инициализация отображения оценки"""
        self.evaluation_text = tk.Text(self.evaluation_frame, wrap=tk.WORD, 
                                      font=('Courier', 10))
        scrollbar = ttk.Scrollbar(self.evaluation_frame, command=self.evaluation_text.yview)
        self.evaluation_text.configure(yscrollcommand=scrollbar.set)
        
        self.evaluation_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.evaluation_text.insert(tk.END, "Загрузите и проанализируйте изображение для получения оценки.\n\n")
    
    def clear_log_display(self):
        """Очищает отображение лога в интерфейсе"""
        self.log_text.delete(1.0, tk.END)
        self.log("Лог интерфейса очищен.")
    
    def open_log_file(self):
        """Открывает текущий файл лога в системном редакторе"""
        try:
            if os.path.exists(self.log_file):
                if sys.platform == "win32":
                    os.startfile(self.log_file)
                elif sys.platform == "darwin":
                    os.system(f"open {self.log_file}")
                else:
                    os.system(f"xdg-open {self.log_file}")
                self.log(f"Открыт файл лога: {self.log_file}")
            else:
                messagebox.showwarning("Файл не найден", "Лог-файл еще не создан или был удален.")
        except Exception as e:
            self.log(f"Ошибка при открытии лог-файла: {str(e)}", level="ERROR")
            messagebox.showerror("Ошибка", f"Не удалось открыть файл лога:\n{str(e)}")
    
    def start_loading_thread(self):
        """Запускает загрузку изображения в отдельном потоке"""
        # Блокируем кнопки во время загрузки
        self.btn_load.config(state='disabled')
        self.btn_cancel.config(state='normal')
        self.cancel_analysis = False
        
        # Сбрасываем прогресс
        self.update_progress(0, "Подготовка к загрузке...", "blue")
        self.update_subprogress(0, "")
        
        # Запускаем загрузку в отдельном потоке
        loading_thread = threading.Thread(target=self.load_image_with_progress)
        loading_thread.daemon = True
        loading_thread.start()
    
    def load_image_with_progress(self):
        """Загружает изображение с индикацией прогресса"""
        try:
            self.start_timer()
            
            self.log("\n" + "="*60)
            self.log("НАЧАЛО ЗАГРУЗКИ ИЗОБРАЖЕНИЯ")
            self.log("="*60)
            
            # Показываем диалог выбора файла в основном потоке
            file_path = self.root.after(0, self.show_file_dialog)
            
            # Ждем результат выбора файла
            while not hasattr(self, 'file_dialog_result'):
                if self.cancel_analysis:
                    self.log("Загрузка отменена пользователем")
                    self.reset_ui_state()
                    return
                time.sleep(0.1)
            
            file_path = self.file_dialog_result
            delattr(self, 'file_dialog_result')
            
            if not file_path or self.cancel_analysis:
                self.log("Загрузка изображения отменена")
                self.reset_ui_state()
                return
            
            # Обновляем прогресс
            self.update_progress(10, f"Чтение файла: {os.path.basename(file_path)}...", "blue")
            
            # Загружаем изображение
            self.log(f"Чтение файла: {file_path}")
            self.image_path = file_path
            
            # Имитация прогресса чтения для больших файлов
            file_size = os.path.getsize(file_path)
            self.log(f"Размер файла: {self.format_file_size(file_size)}")
            
            # Прогресс чтения
            for i in range(10, 50, 5):
                if self.cancel_analysis:
                    break
                self.update_progress(i, f"Чтение данных... {i}%", "blue")
                time.sleep(0.05)  # Имитация загрузки
            
            if self.cancel_analysis:
                self.log("Загрузка отменена во время чтения файла")
                self.reset_ui_state()
                return
            
            # Загрузка изображения с помощью OpenCV
            self.update_progress(50, "Обработка изображения...", "blue")
            self.update_subprogress(0, "Загрузка пикселей...")
            
            self.img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            
            if self.img is None:
                self.log(f"Ошибка: не удалось загрузить изображение {file_path}", level="ERROR")
                self.root.after(0, lambda: messagebox.showerror("Ошибка", "Не удалось загрузить изображение"))
                self.reset_ui_state()
                return
            
            # Преобразование в оттенки серого
            self.update_subprogress(50, "Конвертация в оттенки серого...")
            
            if len(self.img.shape) == 3:
                self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            else:
                self.gray = self.img.copy()
            
            # Имитация обработки
            self.update_subprogress(100, "Завершение обработки...")
            for i in range(50, 90, 10):
                if self.cancel_analysis:
                    break
                self.update_progress(i, f"Обработка изображения... {i}%", "blue")
                time.sleep(0.05)
            
            if self.cancel_analysis:
                self.log("Загрузка отменена во время обработки изображения")
                self.reset_ui_state()
                return
            
            # Финальный прогресс
            self.update_progress(100, "Загрузка завершена!", "green")
            self.update_subprogress(0, "")
            
            self.log(f"Изображение успешно загружено. Размер: {self.img.shape[1]}x{self.img.shape[0]}")
            self.log(f"Тип данных: {self.img.dtype}, Каналы: {self.img.shape[2] if len(self.img.shape) > 2 else 1}")
            
            # Обновляем UI в основном потоке
            self.root.after(0, self.on_image_loaded)
            
            self.stop_timer()
            elapsed = self.get_elapsed_time()
            self.log(f"Время загрузки: {elapsed}")
            
        except Exception as e:
            self.log(f"КРИТИЧЕСКАЯ ОШИБКА при загрузке: {str(e)}", level="ERROR")
            self.root.after(0, lambda: messagebox.showerror("Ошибка", f"Произошла ошибка:\n{str(e)}"))
            self.reset_ui_state()
    
    def show_file_dialog(self):
        """Показывает диалог выбора файла"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
                      ("All files", "*.*")]
        )
        self.file_dialog_result = file_path
        return file_path
    
    def on_image_loaded(self):
        """Вызывается после успешной загрузки изображения"""
        # Активируем кнопку анализа
        self.btn_analyze.config(state='normal')
        
        # Обновляем информацию о файле
        self.update_file_info()
        
        # Деактивируем кнопку отмены
        self.btn_cancel.config(state='disabled')
        
        # Разблокируем кнопку загрузки
        self.btn_load.config(state='normal')
        
        # Показываем уведомление
        self.log("Изображение готово к анализу.")
    
    def start_analysis_thread(self):
        """Запускает анализ в отдельном потоке"""
        if self.img is None:
            return
        
        # Блокируем кнопки во время анализа
        self.btn_load.config(state='disabled')
        self.btn_analyze.config(state='disabled')
        self.btn_cancel.config(state='normal')
        self.cancel_analysis = False
        
        # Запускаем анализ в отдельном потоке
        analysis_thread = threading.Thread(target=self.perform_full_analysis)
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def cancel_current_operation(self):
        """Отменяет текущую операцию (загрузку или анализ)"""
        self.cancel_analysis = True
        self.log("Запрос на отмену операции...")
        self.update_progress(0, "Отмена операции...", "orange")
        self.btn_cancel.config(state='disabled')
    
    def reset_ui_state(self):
        """Сбрасывает состояние UI после отмены или ошибки"""
        self.root.after(0, lambda: self.btn_load.config(state='normal'))
        self.root.after(0, lambda: self.btn_analyze.config(state='disabled'))
        self.root.after(0, lambda: self.btn_cancel.config(state='disabled'))
        self.root.after(0, lambda: self.update_progress(0, "Операция отменена", "orange"))
        self.root.after(0, lambda: self.update_subprogress(0, ""))
        self.stop_timer()
    
    def update_progress(self, value, message="", color="black"):
        """Обновляет основной прогресс-бар"""
        def update():
            self.progress_var.set(value)
            self.progress_label.config(text=message, foreground=color)
            self.update_time_display()
        
        self.root.after(0, update)
    
    def update_subprogress(self, value, message=""):
        """Обновляет под-прогресс-бар"""
        def update():
            self.subprogress_var.set(value)
            if message:
                self.subprogress_bar.config(takefocus=1)
            else:
                self.subprogress_bar.config(takefocus=0)
        
        self.root.after(0, update)
    
    def update_time_display(self):
        """Обновляет отображение времени"""
        if self.timer_running and self.start_time:
            elapsed = time.time() - self.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            self.time_label.config(text=f"Время: {minutes:02d}:{seconds:02d}")
    
    def start_timer(self):
        """Запускает таймер"""
        self.start_time = time.time()
        self.timer_running = True
    
    def stop_timer(self):
        """Останавливает таймер"""
        self.timer_running = False
    
    def get_elapsed_time(self):
        """Возвращает прошедшее время в формате MM:SS"""
        if self.start_time:
            elapsed = time.time() - self.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            return f"{minutes:02d}:{seconds:02d}"
        return "--:--"
    
    def perform_full_analysis(self):
        """Выполняет полный анализ изображения"""
        try:
            self.start_timer()
            
            self.log("\n" + "="*60)
            self.log("НАЧАЛО ПОЛНОГО АНАЛИЗА ИЗОБРАЖЕНИЯ")
            self.log("="*60)
            
            # Шаг 1: Пространственный анализ
            self.update_progress(0, "Пространственный анализ...", "blue")
            self.log("\n--- ШАГ 1: Пространственный анализ ---")
            
            if self.cancel_analysis:
                self.log("Анализ отменен пользователем")
                self.reset_ui_state()
                return
            
            self.perform_spatial_analysis_with_progress()
            self.update_progress(25, "Пространственный анализ завершен", "green")
            time.sleep(0.3)
            
            # Шаг 2: Частотный анализ
            if self.cancel_analysis:
                self.log("Анализ отменен пользователем")
                self.reset_ui_state()
                return
            
            self.update_progress(25, "Частотный анализ (ДПФ/ДКП)...", "blue")
            self.log("\n--- ШАГ 2: Частотный анализ ---")
            
            self.perform_frequency_analysis_with_progress()
            self.update_progress(50, "Частотный анализ завершен", "green")
            time.sleep(0.3)
            
            # Шаг 3: Анализ текстуры и энтропии
            if self.cancel_analysis:
                self.log("Анализ отменен пользователем")
                self.reset_ui_state()
                return
            
            self.update_progress(50, "Анализ текстуры и энтропии...", "blue")
            self.log("\n--- ШАГ 3: Анализ текстуры и энтропии ---")
            
            self.perform_texture_analysis_with_progress()
            self.update_progress(75, "Анализ текстуры завершен", "green")
            time.sleep(0.3)
            
            # Шаг 4: Оценка для стеганографии
            if self.cancel_analysis:
                self.log("Анализ отменен пользователем")
                self.reset_ui_state()
                return
            
            self.update_progress(75, "Оценка пригодности для стеганографии...", "blue")
            self.log("\n--- ШАГ 4: Оценка для стеганографии ---")
            
            self.update_statistics()
            self.perform_steganalysis_evaluation()
            self.update_progress(95, "Оценка завершена", "green")
            time.sleep(0.3)
            
            # Сохранение результатов
            if self.cancel_analysis:
                self.log("Анализ отменен пользователем")
                self.reset_ui_state()
                return
            
            self.update_progress(95, "Сохранение результатов...", "blue")
            self.log("\n--- СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ---")
            
            self.save_results_json()
            self.update_progress(100, "Анализ завершен успешно!", "green")
            
            self.log("\n" + "="*60)
            self.log("АНАЛИЗ ЗАВЕРШЕН УСПЕШНО")
            self.log("="*60)
            
            elapsed = self.get_elapsed_time()
            self.log(f"Общее время анализа: {elapsed}")
            
            # Разблокируем кнопки
            self.root.after(0, self.on_analysis_complete)
            
        except Exception as e:
            self.log(f"КРИТИЧЕСКАЯ ОШИБКА при анализе: {str(e)}", level="ERROR")
            self.update_progress(0, f"Ошибка: {str(e)[:50]}...", "red")
            self.root.after(0, lambda: messagebox.showerror("Ошибка анализа", f"Произошла ошибка:\n{str(e)}"))
            self.reset_ui_state()
    
    def on_analysis_complete(self):
        """Вызывается после завершения анализа"""
        self.btn_load.config(state='normal')
        self.btn_analyze.config(state='normal')
        self.btn_cancel.config(state='disabled')
        self.stop_timer()
    
    def perform_spatial_analysis_with_progress(self):
        """Пространственный анализ с индикацией прогресса"""
        self.log("Начало пространственного анализа...")
        
        if self.img is None:
            self.log("Ошибка: изображение не загружено", level="ERROR")
            return
        
        # Очищаем графики
        for i, ax in enumerate(self.axes_spatial.flatten()):
            if self.cancel_analysis:
                return
            ax.clear()
            progress = (i / len(self.axes_spatial.flatten())) * 100
            self.update_subprogress(progress, f"Очистка графиков... {int(progress)}%")
        
        # Преобразование в RGB для отображения
        self.update_subprogress(10, "Конвертация цветов...")
        img_rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        
        self.update_subprogress(20, "Отображение изображения...")
        # 1. Исходное изображение
        self.axes_spatial[0, 0].imshow(img_rgb)
        self.axes_spatial[0, 0].set_title('Исходное изображение (RGB)', fontsize=10)
        self.axes_spatial[0, 0].axis('off')
        
        self.update_subprogress(30, "Обработка яркостного канала...")
        # 2. Изображение в оттенках серого
        self.axes_spatial[0, 1].imshow(self.gray, cmap='gray')
        self.axes_spatial[0, 1].set_title('Яркостный канал', fontsize=10)
        self.axes_spatial[0, 1].axis('off')
        
        self.update_subprogress(40, "Расчет разностей каналов...")
        # 3. Разности цветовых каналов
        if len(self.img.shape) > 2:
            diff_rg = cv2.absdiff(self.img[:,:,2], self.img[:,:,1])
            self.axes_spatial[0, 2].imshow(diff_rg, cmap='hot')
            self.axes_spatial[0, 2].set_title('Разность R-G каналов', fontsize=10)
            self.axes_spatial[0, 2].axis('off')
        
        self.update_subprogress(50, "Расчет гистограммы яркости...")
        # 4. Гистограмма яркости
        hist_gray = cv2.calcHist([self.gray], [0], None, [256], [0, 256])
        self.axes_spatial[1, 0].plot(hist_gray, color='black', linewidth=1)
        self.axes_spatial[1, 0].set_title('Гистограмма яркости', fontsize=10)
        self.axes_spatial[1, 0].set_xlabel('Яркость (0-255)')
        self.axes_spatial[1, 0].set_ylabel('Частота')
        self.axes_spatial[1, 0].grid(True, alpha=0.3)
        self.axes_spatial[1, 0].set_xlim([0, 255])
        
        self.update_subprogress(60, "Расчет цветных гистограмм...")
        # 5. Цветные гистограммы
        colors = ('r', 'g', 'b')
        color_names = ('Red', 'Green', 'Blue')
        
        for i, (color, name) in enumerate(zip(colors, color_names)):
            if self.cancel_analysis:
                return
            hist = cv2.calcHist([self.img], [i], None, [256], [0, 256])
            self.axes_spatial[1, 1].plot(hist, color=color, alpha=0.7, 
                                        linewidth=1, label=name)
            progress = 60 + (i / len(colors)) * 20
            self.update_subprogress(progress, f"Гистограмма {name}...")
        
        self.axes_spatial[1, 1].set_title('Гистограммы RGB каналов', fontsize=10)
        self.axes_spatial[1, 1].set_xlabel('Значение (0-255)')
        self.axes_spatial[1, 1].set_ylabel('Частота')
        self.axes_spatial[1, 1].legend(fontsize=8)
        self.axes_spatial[1, 1].grid(True, alpha=0.3)
        self.axes_spatial[1, 1].set_xlim([0, 255])
        
        self.update_subprogress(80, "Расчет кумулятивной гистограммы...")
        # 6. Кумулятивная гистограмма
        cum_hist = np.cumsum(hist_gray) / hist_gray.sum()
        self.axes_spatial[1, 2].plot(cum_hist, color='purple', linewidth=1)
        self.axes_spatial[1, 2].set_title('Кумулятивная гистограмма', fontsize=10)
        self.axes_spatial[1, 2].set_xlabel('Яркость (0-255)')
        self.axes_spatial[1, 2].set_ylabel('Вероятность')
        self.axes_spatial[1, 2].grid(True, alpha=0.3)
        self.axes_spatial[1, 2].set_xlim([0, 255])
        self.axes_spatial[1, 2].set_ylim([0, 1])
        
        self.update_subprogress(90, "Отрисовка графиков...")
        self.fig_spatial.tight_layout()
        self.canvas_spatial.draw()
        
        # Сохраняем результаты
        self.analysis_results['spatial'] = {
            'histogram_mean': np.mean(self.gray),
            'histogram_std': np.std(self.gray),
            'histogram_min': np.min(self.gray),
            'histogram_max': np.max(self.gray)
        }
        
        self.update_subprogress(100, "Пространственный анализ завершен")
        self.log("Пространственный анализ завершен успешно")
    
    def perform_frequency_analysis_with_progress(self):
        """Частотный анализ с индикацией прогресса - ИСПРАВЛЕННАЯ ВЕРСИЯ"""
        self.log("Начало частотного анализа...")
        
        if self.gray is None:
            self.log("Ошибка: изображение не загружено", level="ERROR")
            return
        
        # Создаем 4x2 сетку графиков
        if not hasattr(self, 'fig_freq_updated'):
            self.fig_freq.clf()
            self.axes_freq = self.fig_freq.subplots(4, 2)
            self.fig_freq.set_size_inches(12, 16)
            self.fig_freq_updated = True
        
        # Очищаем все графики
        for i in range(4):
            for j in range(2):
                if self.cancel_analysis:
                    return
                self.axes_freq[i, j].clear()
        
        self.update_subprogress(5, "Расчет ДПФ...")
        
        # 1. Анализ ДПФ с использованием новых функций
        dft_viz_data = create_dft_visualization_data(self.gray)
        magnitude_spectrum = dft_viz_data['dft_data']['magnitude_spectrum']
        radial_profile = dft_viz_data['radial_profile']
        hf_data = dft_viz_data['hf_data']
        ac_data = dft_viz_data['ac_data']
        
        self.hf_ratio = hf_data['hf_ratio']
        self.dct_std = ac_data['dct_std']
        
        rows, cols = self.gray.shape
        
        self.update_subprogress(25, "Отрисовка спектра ДПФ...")
        
        # График 1: Спектр ДПФ
        im = self.axes_freq[0, 0].imshow(
            magnitude_spectrum, 
            cmap='hot',
            aspect='auto',
            origin='lower'
        )
        self.axes_freq[0, 0].set_title('Спектр ДПФ (логарифмическая шкала)', fontsize=10)
        self.axes_freq[0, 0].set_xlabel('Горизонтальные частоты')
        self.axes_freq[0, 0].set_ylabel('Вертикальные частоты')
        plt.colorbar(im, ax=self.axes_freq[0, 0], fraction=0.046, pad=0.04, label='Амплитуда (дБ)')
        
        # График 2: Радиальный профиль
        max_radius = min(rows//2, cols//2)
        self.axes_freq[0, 1].plot(np.arange(0, len(radial_profile[:max_radius//2])), 
                                 radial_profile[:max_radius//2], 
                                 color='blue', linewidth=1.5)
        self.axes_freq[0, 1].set_title('Радиальный профиль спектра', fontsize=10)
        self.axes_freq[0, 1].set_xlabel('Радиус от центра (пикс.)')
        self.axes_freq[0, 1].set_ylabel('Средняя амплитуда')
        self.axes_freq[0, 1].grid(True, alpha=0.3)
        
        self.update_subprogress(35, "Анализ высокочастотных компонентов...")
        
        # График 3: ВЧ компоненты
        mask_visual = np.zeros((rows, cols))
        mask_visual[hf_data['mask']] = magnitude_spectrum[hf_data['mask']]
        
        im2 = self.axes_freq[1, 0].imshow(
            mask_visual, 
            cmap='hot',
            aspect='auto',
            origin='lower'
        )
        self.axes_freq[1, 0].set_title(f'ВЧ компоненты ({self.hf_ratio:.2%} энергии)', fontsize=10)
        self.axes_freq[1, 0].set_xlabel('Горизонтальные частоты')
        self.axes_freq[1, 0].set_ylabel('Вертикальные частоты')
        plt.colorbar(im2, ax=self.axes_freq[1, 0], fraction=0.046, pad=0.04, label='Амплитуда (дБ)')
        
        self.update_subprogress(45, "Расчет распределения AC коэффициентов ДКП...")
        
        # График 4: Распределение AC коэффициентов
        if len(ac_data['ac_coeffs']) > 0:
            self.axes_freq[1, 1].hist(ac_data['ac_coeffs'], bins=100, color='green', alpha=0.7, 
                                     edgecolor='black', linewidth=0.5, density=True)
        self.axes_freq[1, 1].set_title('Плотность распределения AC коэффициентов ДКП', fontsize=10)
        self.axes_freq[1, 1].set_xlabel('Значение коэффициента')
        self.axes_freq[1, 1].set_ylabel('Плотность вероятности')
        self.axes_freq[1, 1].grid(True, alpha=0.3)
        
        self.update_subprogress(55, "Анализ ДКП 8х8 блоков (зигзаг-сканирование)...")
        
        # 2. Анализ ДКП с зигзаг-сканированием с использованием новых функций
        dct_viz_data = create_dct_visualization_data(self.gray)
        dct_data = dct_viz_data['dct_data']
        example_dct = dct_viz_data['example_dct']
        energy_data = dct_viz_data['energy_data']
        threshold_positions = dct_viz_data['threshold_positions']
        zigzag_x, zigzag_y = dct_viz_data['zigzag_path']
        
        dct_blocks_abs_sum = dct_data['dct_blocks_abs_sum']
        cumsum_table = dct_data['cumsum_table']
        
        self.update_subprogress(70, "Построение тепловой карты ДКП...")
        
        # График 5: Тепловая карта ДКП блока 8x8
        im3 = self.axes_freq[2, 0].imshow(
            example_dct, 
            cmap='RdBu_r',
            aspect='auto',
            origin='upper',
            vmin=-np.max(np.abs(example_dct)),
            vmax=np.max(np.abs(example_dct))
        )
        
        # Добавляем аннотации значений
        for i in range(8):
            for j in range(8):
                val = example_dct[i, j]
                color = 'white' if abs(val) > np.max(np.abs(example_dct)) * 0.5 else 'black'
                self.axes_freq[2, 0].text(j, i, f'{val:.1f}', 
                                        ha='center', va='center', 
                                        color=color, fontsize=7)
        
        self.axes_freq[2, 0].set_title('ДКП блока 8x8 (пример)', fontsize=10)
        self.axes_freq[2, 0].set_xlabel('Горизонтальная частота (u)')
        self.axes_freq[2, 0].set_ylabel('Вертикальная частота (v)')
        plt.colorbar(im3, ax=self.axes_freq[2, 0], fraction=0.046, pad=0.04, label='Значение')
        
        # Добавляем стрелку зигзаг-сканирования
        self.axes_freq[2, 0].plot(zigzag_x[:20], zigzag_y[:20], 'y-', linewidth=1.5, alpha=0.7, label='Зигзаг-путь')
        self.axes_freq[2, 0].legend(fontsize=8, loc='upper right')
        
        self.update_subprogress(80, "Построение таблицы кумулятивных сумм...")
        
        # График 6: Таблица кумулятивных сумм 8x8
        im4 = self.axes_freq[2, 1].imshow(
            np.log1p(cumsum_table),
            cmap='viridis',
            aspect='auto',
            origin='upper'
        )
        
        # Добавляем аннотации
        for i in range(8):
            for j in range(8):
                val = cumsum_table[i, j]
                self.axes_freq[2, 1].text(j, i, f'{int(val)}', 
                                        ha='center', va='center', 
                                        color='white' if val > np.max(cumsum_table)/2 else 'black',
                                        fontsize=6)
        
        self.axes_freq[2, 1].set_title('Кумулятивная сумма |ДКП| по блокам (лог. шкала)', fontsize=10)
        self.axes_freq[2, 1].set_xlabel('Горизонтальная частота (u)')
        self.axes_freq[2, 1].set_ylabel('Вертикальная частота (v)')
        
        # Добавляем номера зигзаг
        zigzag_indices = np.zeros((8, 8), dtype=int)
        zigzag_order = generate_zigzag_order()
        
        for idx, pos in enumerate(zigzag_order):
            i = pos // 8
            j = pos % 8
            zigzag_indices[i, j] = idx
        
        for i in range(8):
            for j in range(8):
                idx = zigzag_indices[i, j]
                self.axes_freq[2, 1].text(j + 0.35, i - 0.35, f'({idx})', 
                                        ha='left', va='top', 
                                        color='red', fontsize=5, alpha=0.7)
        
        plt.colorbar(im4, ax=self.axes_freq[2, 1], fraction=0.046, pad=0.04, label='log(1+Сумма)')
        
        self.update_subprogress(90, "Построение графика распределения по зигзаг...")
        
        # График 7: График кумулятивной суммы по зигзаг-номерам
        zigzag_numbers = np.arange(64)
        
        self.axes_freq[3, 0].bar(zigzag_numbers, dct_blocks_abs_sum, 
                                color='skyblue', edgecolor='navy', alpha=0.7)
        
        # Добавляем накопленную сумму
        cumulative = np.cumsum(dct_blocks_abs_sum)
        self.axes_freq[3, 0].plot(zigzag_numbers, cumulative, 'r-', linewidth=2, marker='o', 
                                 markersize=4, label='Накопленная сумма')
        
        self.axes_freq[3, 0].set_title('Распределение |ДКП| по зигзаг-позициям', fontsize=10)
        self.axes_freq[3, 0].set_xlabel('Номер позиции в зигзаг-сканировании (0-63)')
        self.axes_freq[3, 0].set_ylabel('Сумма |коэффициентов|')
        self.axes_freq[3, 0].grid(True, alpha=0.3)
        self.axes_freq[3, 0].legend(fontsize=8)
        
        # Размечаем важные точки
        dc_pos = 0
        low_freq_end = 10
        mid_freq_end = 35
        
        self.axes_freq[3, 0].axvspan(dc_pos, low_freq_end, alpha=0.1, color='green', label='Низкие частоты')
        self.axes_freq[3, 0].axvspan(low_freq_end, mid_freq_end, alpha=0.1, color='yellow', label='Средние частоты')
        self.axes_freq[3, 0].axvspan(mid_freq_end, 63, alpha=0.1, color='red', label='Высокие частоты')
        
        # График 8: Относительное распределение энергии
        energy_percentage = energy_data['energy_percentage']
        cumulative_percentage = energy_data['cumulative_percentage']
        
        self.axes_freq[3, 1].plot(zigzag_numbers, energy_percentage, 'b-', 
                                 linewidth=1.5, marker='s', markersize=3, 
                                 label='% энергии на позиции')
        self.axes_freq[3, 1].plot(zigzag_numbers, cumulative_percentage, 'g-', 
                                 linewidth=2, marker='o', markersize=4,
                                 label='Накопленный %')
        
        # Линии для 80%, 90%, 95% энергии
        for threshold in [80, 90, 95]:
            idx = np.where(cumulative_percentage >= threshold)[0]
            if len(idx) > 0:
                pos = idx[0]
                self.axes_freq[3, 1].axhline(y=threshold, color='r', linestyle='--', alpha=0.5, linewidth=0.8)
                self.axes_freq[3, 1].axvline(x=pos, color='r', linestyle='--', alpha=0.5, linewidth=0.8)
                self.axes_freq[3, 1].text(pos, threshold, f' {threshold}%', 
                                         color='r', fontsize=8, va='bottom')
        
        self.axes_freq[3, 1].set_title('Распределение энергии ДКП по зигзаг', fontsize=10)
        self.axes_freq[3, 1].set_xlabel('Номер позиции в зигзаг-сканировании')
        self.axes_freq[3, 1].set_ylabel('Процент энергии (%)')
        self.axes_freq[3, 1].grid(True, alpha=0.3)
        self.axes_freq[3, 1].legend(fontsize=8)
        self.axes_freq[3, 1].set_ylim([0, 105])
        
        self.update_subprogress(95, "Отрисовка графиков...")
        self.fig_freq.tight_layout()
        self.canvas_freq.draw()
        
        # Сохраняем результаты для оценки стего
        self.dct_analysis_results = {
            'zigzag_coeffs': dct_blocks_abs_sum,
            'cumulative_energy': cumulative_percentage,
            'low_freq_energy_ratio': energy_data['low_freq_energy_ratio'],
            'mid_freq_energy_ratio': energy_data['mid_freq_energy_ratio'],
            'high_freq_energy_ratio': energy_data['high_freq_energy_ratio'],
            'positions_for_80_percent': threshold_positions.get('position_80_percent', 63),
            'positions_for_90_percent': threshold_positions.get('position_90_percent', 63),
            'positions_for_95_percent': threshold_positions.get('position_95_percent', 63)
        }
        
        # Оценка пригодности
        combined_results = get_combined_frequency_analysis(self.gray)
        stego_assessment = assess_stego_suitability_from_frequency(combined_results)
        
        self.log(f"Анализ ДКП завершен. Блоков: {dct_data['block_count']}")
        self.log(f"Энергия в НЧ: {energy_data['low_freq_energy_ratio']:.2%}, СЧ: {energy_data['mid_freq_energy_ratio']:.2%}, ВЧ: {energy_data['high_freq_energy_ratio']:.2%}")
        self.log(f"Пригодность для стего: {stego_assessment['suitability']} ({stego_assessment['score']}/{stego_assessment['max_score']})")
        
        self.update_subprogress(100, "Частотный анализ завершен")
        self.log("Частотный анализ завершен успешно")
        
    def perform_texture_analysis_with_progress(self):
            """Анализ текстуры и энтропии с индикацией прогресса"""
            self.log("Начало анализа текстуры и энтропии...")
            
            if self.gray is None:
                self.log("Ошибка: изображение не загружено", level="ERROR")
                return
            
            # Очищаем графики
            for i, ax in enumerate(self.axes_texture.flatten()):
                if self.cancel_analysis:
                    return
                ax.clear()
                progress = (i / len(self.axes_texture.flatten())) * 100
                self.update_subprogress(progress, f"Очистка графиков... {int(progress)}%")
            
            self.update_subprogress(10, "Расчет локальной энтропии...")
            # 1. Локальная энтропия
            window_size = 7
            local_entropy = self.calculate_local_entropy_with_progress(self.gray, window_size)
            
            im1 = self.axes_texture[0, 0].imshow(local_entropy, cmap='viridis')
            self.axes_texture[0, 0].set_title(f'Локальная энтропия (окно {window_size}x{window_size})', 
                                            fontsize=10)
            self.axes_texture[0, 0].axis('off')
            plt.colorbar(im1, ax=self.axes_texture[0, 0], fraction=0.046, pad=0.04)
            
            self.update_subprogress(40, "Расчет градиентов (оператор Собеля)...")
            # 2. Градиенты
            sobelx = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            
            im2 = self.axes_texture[0, 1].imshow(gradient_magnitude, cmap='plasma')
            self.axes_texture[0, 1].set_title('Величина градиента (текстура)', fontsize=10)
            self.axes_texture[0, 1].axis('off')
            plt.colorbar(im2, ax=self.axes_texture[0, 1], fraction=0.046, pad=0.04)
            
            self.update_subprogress(60, "Построение гистограммы градиентов...")
            # 3. Гистограмма градиентов
            self.axes_texture[1, 0].hist(gradient_magnitude.flatten(), bins=50, 
                                        color='red', alpha=0.7, edgecolor='black', linewidth=0.5)
            self.axes_texture[1, 0].set_title('Распределение градиентов', fontsize=10)
            self.axes_texture[1, 0].set_xlabel('Величина градиента')
            self.axes_texture[1, 0].set_ylabel('Частота')
            self.axes_texture[1, 0].grid(True, alpha=0.3)
            
            self.update_subprogress(80, "Расчет разностей соседних пикселей...")
            # 4. Разности соседних пикселей
            # Для больших изображений берем выборку
            sample_size = min(100000, self.gray.size)
            if self.gray.size > sample_size:
                indices = np.random.choice(self.gray.size, sample_size, replace=False)
                sampled_gray = self.gray.flatten()[indices].reshape(-1, 1)
                diff_horizontal = np.diff(sampled_gray[:sample_size//2], axis=0).flatten()
                diff_vertical = np.diff(sampled_gray[sample_size//2:], axis=0).flatten()
            else:
                diff_horizontal = np.diff(self.gray, axis=1).flatten()
                diff_vertical = np.diff(self.gray, axis=0).flatten()
            
            all_diffs = np.concatenate([diff_horizontal, diff_vertical])
            
            self.axes_texture[1, 1].hist(all_diffs, bins=50, range=(-50, 50), 
                                        color='purple', alpha=0.7, edgecolor='black', linewidth=0.5)
            self.axes_texture[1, 1].set_title('Распределение разностей соседних пикселей', fontsize=10)
            self.axes_texture[1, 1].set_xlabel('Разность значений')
            self.axes_texture[1, 1].set_ylabel('Частота')
            self.axes_texture[1, 1].grid(True, alpha=0.3)
            
            self.update_subprogress(95, "Отрисовка графиков...")
            self.fig_texture.tight_layout()
            self.canvas_texture.draw()
            
            # Сохраняем результаты
            self.gradient_mean = np.mean(gradient_magnitude)
            self.gradient_std = np.std(gradient_magnitude)
            self.diff_std = np.std(all_diffs)
            
            self.update_subprogress(100, "Анализ текстуры завершен")
            self.log("Анализ текстуры и энтропии завершен успешно")
    
    def calculate_local_entropy_with_progress(self, image, window_size=7):
        """Вычисление локальной энтропии с индикацией прогресса"""
        pad_size = window_size // 2
        padded = np.pad(image, pad_size, mode='reflect')
        local_entropy = np.zeros_like(image, dtype=float)
        
        rows, cols = image.shape
        total_pixels = window_size * window_size
        
        # Для больших изображений используем упрощенный расчет
        if rows * cols > 500000:
            self.log(f"Большое изображение ({rows}x{cols}), используется упрощенный расчет энтропии")
            # Используем каждую 4-ю строку и столбец
            step = 4
            for i in range(0, rows, step):
                if self.cancel_analysis:
                    return local_entropy
                for j in range(0, cols, step):
                    window = padded[i:i+window_size, j:j+window_size]
                    hist = np.histogram(window, bins=256, range=(0, 256))[0]
                    hist = hist / total_pixels
                    hist = hist[hist > 0]
                    entropy = -np.sum(hist * np.log2(hist))
                    local_entropy[i, j] = entropy
                
                if i % 100 == 0:
                    progress = (i / rows) * 100
                    self.update_subprogress(10 + progress * 0.3, f"Расчет локальной энтропии... {int(progress)}%")
            
            # Интерполяция для заполнения пропущенных пикселей
            from scipy import interpolate
            x = np.arange(0, cols, step)
            y = np.arange(0, rows, step)
            xx, yy = np.meshgrid(x, y)
            points = np.column_stack((yy.flatten(), xx.flatten()))
            values = local_entropy[::step, ::step].flatten()
            
            grid_x, grid_y = np.mgrid[0:rows, 0:cols]
            local_entropy = interpolate.griddata(points, values, (grid_x, grid_y), method='linear', fill_value=np.mean(values))
        else:
            # Полный расчет для небольших изображений
            for i in range(rows):
                if self.cancel_analysis:
                    return local_entropy
                for j in range(cols):
                    window = padded[i:i+window_size, j:j+window_size]
                    hist = np.histogram(window, bins=256, range=(0, 256))[0]
                    hist = hist / total_pixels
                    hist = hist[hist > 0]
                    entropy = -np.sum(hist * np.log2(hist))
                    local_entropy[i, j] = entropy
                
                if i % 50 == 0:
                    progress = (i / rows) * 100
                    self.update_subprogress(10 + progress * 0.3, f"Расчет локальной энтропии... {int(progress)}%")
        
        return local_entropy
    
    def update_file_info(self):
        """Обновление информации о файле"""
        self.file_info_text.delete(1.0, tk.END)
        
        info = f"Файл: {os.path.basename(self.image_path)}\n"
        info += f"Размер: {self.img.shape[1]} x {self.img.shape[0]} пикс.\n"
        info += f"Каналы: {self.img.shape[2] if len(self.img.shape) > 2 else 1}\n"
        info += f"Тип данных: {self.img.dtype}\n\n"
        
        file_size = os.path.getsize(self.image_path)
        size_str = self.format_file_size(file_size)
        info += f"Размер файла: {size_str}\n"
        
        _, ext = os.path.splitext(self.image_path)
        info += f"Формат: {ext.upper()[1:] if ext else 'Неизвестно'}\n"
        
        self.file_info_text.insert(1.0, info)
        
        self.log("Информация о файле обновлена")
    
    def format_file_size(self, size_bytes):
        """Форматирование размера файла"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0 or unit == 'GB':
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
    
    def update_statistics(self):
        """Обновление статистики"""
        if self.img is None:
            return
        
        self.stats_text.delete(1.0, tk.END)
        
        # Основная статистика
        stats = "ОСНОВНАЯ СТАТИСТИКА:\n"
        stats += "=" * 40 + "\n\n"
        
        # Яркость
        stats += "Яркость (канал Y):\n"
        stats += f"  Среднее: {np.mean(self.gray):.2f}\n"
        stats += f"  Стандартное отклонение: {np.std(self.gray):.2f}\n"
        stats += f"  Минимум: {np.min(self.gray)}\n"
        stats += f"  Максимум: {np.max(self.gray)}\n"
        stats += f"  Динамический диапазон: {np.max(self.gray) - np.min(self.gray)}\n\n"
        
        # Энтропия
        entropy_gray = self.calculate_entropy(self.gray)
        stats += "Энтропия (глобальная):\n"
        stats += f"  Яркость: {entropy_gray:.4f}\n"
        
        if len(self.img.shape) > 2:
            entropy_r = self.calculate_entropy(self.img[:,:,2])
            entropy_g = self.calculate_entropy(self.img[:,:,1])
            entropy_b = self.calculate_entropy(self.img[:,:,0])
            avg_entropy_rgb = (entropy_r + entropy_g + entropy_b) / 3
            
            stats += f"  Red канал: {entropy_r:.4f}\n"
            stats += f"  Green канал: {entropy_g:.4f}\n"
            stats += f"  Blue канал: {entropy_b:.4f}\n"
            stats += f"  Средняя по RGB: {avg_entropy_rgb:.4f}\n\n"
        
        # Частотная статистика
        stats += "ЧАСТОТНАЯ СТАТИСТИКА:\n"
        stats += "=" * 40 + "\n\n"
        
        stats += f"  Доля высокочастотной энергии: {self.hf_ratio:.2%}\n"
        stats += f"  STD AC коэффициентов ДКП: {self.dct_std:.2f}\n\n"
        
        # Текстурная статистика
        stats += "ТЕКСТУРНАЯ СТАТИСТИКА:\n"
        stats += "=" * 40 + "\n\n"
        
        stats += f"  Средний градиент: {self.gradient_mean:.2f}\n"
        stats += f"  STD градиента: {self.gradient_std:.2f}\n"
        stats += f"  STD разностей пикселей: {self.diff_std:.2f}\n"
        
        self.stats_text.insert(1.0, stats)
    
    def calculate_entropy(self, image_channel):
        """Вычисление глобальной энтропии"""
        hist = cv2.calcHist([image_channel], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
        return entropy
    
    def perform_steganalysis_evaluation(self):
        """Оценка пригодности для стеганографии"""
        if self.img is None:
            return
        
        self.evaluation_text.delete(1.0, tk.END)
        
        analysis = "ОЦЕНКА ДЛЯ СТЕГАНОГРАФИИ:\n"
        analysis += "=" * 50 + "\n\n"
        
        # Вычисляем метрики
        entropy_gray = self.calculate_entropy(self.gray)
        
        if len(self.img.shape) > 2:
            entropy_r = self.calculate_entropy(self.img[:,:,2])
            entropy_g = self.calculate_entropy(self.img[:,:,1])
            entropy_b = self.calculate_entropy(self.img[:,:,0])
            avg_entropy_rgb = (entropy_r + entropy_g + entropy_b) / 3
        else:
            avg_entropy_rgb = entropy_gray
        
        # Критерии оценки
        criteria = {
            'Энтропия (>7.0 отлично)': avg_entropy_rgb,
            'STD яркости (>40 хорошо)': np.std(self.gray),
            'ВЧ энергия (>0.3 хорошо)': self.hf_ratio,
            'STD градиента (>15 хорошо)': self.gradient_std,
            'STD разностей (>10 хорошо)': self.diff_std
        }
        
        # Оценка по каждому критерию
        self.total_score = 0
        self.max_score = len(criteria) * 2
        
        for criterion, value in criteria.items():
            if 'Энтропия' in criterion:
                if value > 7.2:
                    score = 2
                    rating = "✓✓ Отлично"
                elif value > 6.5:
                    score = 1.5
                    rating = "✓ Хорошо"
                elif value > 5.8:
                    score = 1
                    rating = "~ Удовлетворительно"
                else:
                    score = 0
                    rating = "✗ Плохо"
                    
            elif 'STD яркости' in criterion:
                if value > 50:
                    score = 2
                    rating = "✓✓ Отлично"
                elif value > 40:
                    score = 1.5
                    rating = "✓ Хорошо"
                elif value > 30:
                    score = 1
                    rating = "~ Удовлетворительно"
                else:
                    score = 0
                    rating = "✗ Плохо"
                    
            elif 'ВЧ энергия' in criterion:
                if value > 0.35:
                    score = 2
                    rating = "✓✓ Отлично"
                elif value > 0.25:
                    score = 1.5
                    rating = "✓ Хорошо"
                elif value > 0.15:
                    score = 1
                    rating = "~ Удовлетворительно"
                else:
                    score = 0
                    rating = "✗ Плохо"
                    
            elif 'STD градиента' in criterion:
                if value > 20:
                    score = 2
                    rating = "✓✓ Отлично"
                elif value > 15:
                    score = 1.5
                    rating = "✓ Хорошо"
                elif value > 10:
                    score = 1
                    rating = "~ Удовлетворительно"
                else:
                    score = 0
                    rating = "✗ Плохо"
                    
            elif 'STD разностей' in criterion:
                if value > 15:
                    score = 2
                    rating = "✓✓ Отлично"
                elif value > 10:
                    score = 1.5
                    rating = "✓ Хорошо"
                elif value > 5:
                    score = 1
                    rating = "~ Удовлетворительно"
                else:
                    score = 0
                    rating = "✗ Плохо"
            
            analysis += f"{criterion}:\n"
            analysis += f"  Значение: {value:.3f} | Оценка: {rating}\n\n"
            self.total_score += score
        
        # Итоговая оценка
        self.final_score_percent = (self.total_score / self.max_score) * 100
        
        analysis += "\n" + "=" * 50 + "\n"
        analysis += "ИТОГОВАЯ ОЦЕНКА:\n\n"
        analysis += f"Общий балл: {self.total_score:.1f}/{self.max_score}\n"
        analysis += f"Процент: {self.final_score_percent:.1f}%\n\n"
        
        if self.final_score_percent > 80:
            self.suitability = "✓✓ ОТЛИЧНО подходит для стеганографии"
            self.recommendation = "Идеальный контейнер. Можно использовать для скрытия данных с высокой емкостью."
            color = "darkgreen"
        elif self.final_score_percent > 60:
            self.suitability = "✓ ХОРОШО подходит для стеганографии"
            self.recommendation = "Хороший контейнер. Подходит для большинства методов скрытия."
            color = "green"
        elif self.final_score_percent > 40:
            self.suitability = "~ УДОВЛЕТВОРИТЕЛЬНО"
            self.recommendation = "Может использоваться для стеганографии с ограничениями по объему данных."
            color = "orange"
        else:
            self.suitability = "✗ ПЛОХО подходит для стеганографии"
            self.recommendation = "Не рекомендуется для скрытия данных. Легко обнаружить факт встраивания."
            color = "red"
        
        analysis += f"Пригодность: {self.suitability}\n\n"
        analysis += f"Рекомендация:\n{self.recommendation}\n\n"
        
        # Рекомендации по методам
        analysis += "Рекомендуемые методы:\n"
        
        if entropy_gray > 7.0 and self.hf_ratio > 0.3:
            analysis += "  • Адаптивные методы (HILL, WOW, S-UNIWARD)\n"
            analysis += "  • Частотные методы (DCT, DWT)\n"
            analysis += "  • LSB-методы (с осторожностью)\n"
        elif entropy_gray > 6.0:
            analysis += "  • Блочные методы (F5, J-UNIWARD для JPEG)\n"
            analysis += "  • Адаптивные методы с ограничениями\n"
        else:
            analysis += "  • Простые методы с низкой емкостью\n"
            analysis += "  • Не рекомендуется для серьезного скрытия\n"
        
        self.evaluation_text.insert(1.0, analysis)
    
    def init_spatial_plots(self):
        """Инициализация графиков пространственного анализа"""
        self.fig_spatial, self.axes_spatial = plt.subplots(2, 3, figsize=(12, 8))
        self.canvas_spatial = FigureCanvasTkAgg(self.fig_spatial, master=self.spatial_frame)
        self.canvas_spatial.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        for ax in self.axes_spatial.flatten():
            ax.clear()
            ax.text(0.5, 0.5, 'Загрузите изображение', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12, color='gray')
            ax.axis('off')
        
        self.canvas_spatial.draw()
    
    def init_frequency_plots(self):
        """Инициализация графиков частотного анализа"""
        self.fig_freq, self.axes_freq = plt.subplots(2, 2, figsize=(10, 8))
        self.canvas_freq = FigureCanvasTkAgg(self.fig_freq, master=self.freq_frame)
        self.canvas_freq.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        for ax in self.axes_freq.flatten():
            ax.clear()
            ax.text(0.5, 0.5, 'Загрузите изображение', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12, color='gray')
            ax.axis('off')
        
        self.canvas_freq.draw()
    
    def init_texture_plots(self):
        """Инициализация графиков анализа текстуры"""
        self.fig_texture, self.axes_texture = plt.subplots(2, 2, figsize=(10, 8))
        self.canvas_texture = FigureCanvasTkAgg(self.fig_texture, master=self.texture_frame)
        self.canvas_texture.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        for ax in self.axes_texture.flatten():
            ax.clear()
            ax.text(0.5, 0.5, 'Загрузите изображение', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12, color='gray')
            ax.axis('off')
        
        self.canvas_texture.draw()

    def init_block_selection_plot(self):
        """Инициализация графика для выбора блока"""
        self.fig_block_select, self.ax_block_select = plt.subplots(figsize=(10, 8))
        self.canvas_block_select = FigureCanvasTkAgg(self.fig_block_select, 
                                                   master=self.block_select_plot_frame)
        self.canvas_block_select.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Отображаем placeholder
        self.ax_block_select.text(0.5, 0.5, 'Загрузите изображение и выберите блок',
                                 horizontalalignment='center', verticalalignment='center',
                                 transform=self.ax_block_select.transAxes, fontsize=12)
        self.ax_block_select.axis('off')
        self.canvas_block_select.draw()
        
        self.block_selector = None
    
    def on_image_loaded(self):
        """Вызывается после успешной загрузки изображения"""
        # Существующий код...
        self.btn_analyze.config(state='normal')
        self.update_file_info()
        self.btn_cancel.config(state='disabled')
        self.btn_load.config(state='normal')
        self.log("Изображение готово к анализу.")
        
        # НОВОЕ: активируем кнопки выбора блока
        self.btn_analyze_block.config(state='normal')
        self.btn_reset_block.config(state='normal')
        
        # Инициализируем выбор блока на изображении
        self.init_block_selection()
    
    def init_block_selection(self):
        """Инициализирует выбор блока на загруженном изображении"""
        if self.gray is None:
            return
        
        # Очищаем предыдущий график
        self.ax_block_select.clear()
        
        # Создаем селектор блока
        self.block_selector = BlockSelector(
            self.ax_block_select, self.gray, self.on_block_selected
        )
        
        self.ax_block_select.set_title('Выберите блок 8x8 (клик и перетаскивание)')
        self.ax_block_select.set_xlabel('X координата')
        self.ax_block_select.set_ylabel('Y координата')
        
        self.canvas_block_select.draw()
        self.log("Готов к выбору блока 8x8. Используйте мышь для выделения области.")
    
    def on_block_selected(self, x, y, block):
        """Callback при выборе блока"""
        self.selected_block_coords = (x, y)
        self.selected_block_data = block
        
        # Обновляем информацию о координатах
        self.coords_text.config(state='normal')
        self.coords_text.delete(1.0, tk.END)
        self.coords_text.insert(tk.END, f"Координаты: X={x}, Y={y}\n")
        self.coords_text.insert(tk.END, f"Размер: 8x8 пикселей\n")
        self.coords_text.insert(tk.END, f"Диапазон значений: {np.min(block)}-{np.max(block)}")
        self.coords_text.config(state='disabled')
        
        # Обновляем таблицу значений
        self.update_block_values_table(block)
        
        self.log(f"Выбран блок 8x8 по координатам: X={x}, Y={y}")
    
    def update_block_values_table(self, block):
        """Обновляет таблицу значений пикселей блока"""
        if block is None:
            return
        
        self.block_values_text.config(state='normal')
        self.block_values_text.delete(1.0, tk.END)
        
        # Заголовок
        self.block_values_text.insert(tk.END, "   " + " ".join([f"{i:>4}" for i in range(8)]) + "\n")
        self.block_values_text.insert(tk.END, "  " + "-" * 41 + "\n")
        
        # Значения пикселей
        for i in range(8):
            row_text = f"{i:2}|"
            for j in range(8):
                row_text += f"{int(block[i, j]):>4} "
            self.block_values_text.insert(tk.END, row_text + "\n")
        
        # Статистика
        self.block_values_text.insert(tk.END, "\nСтатистика:\n")
        self.block_values_text.insert(tk.END, f"  Среднее: {np.mean(block):.1f}\n")
        self.block_values_text.insert(tk.END, f"  Стандартное отклонение: {np.std(block):.1f}\n")
        self.block_values_text.insert(tk.END, f"  Минимум: {np.min(block)}\n")
        self.block_values_text.insert(tk.END, f"  Максимум: {np.max(block)}\n")
        
        self.block_values_text.config(state='disabled')
    
    def analyze_selected_block(self):
        """Анализирует выбранный блок"""
        if self.selected_block_data is None:
            messagebox.showwarning("Блок не выбран", "Сначала выберите блок 8x8 на изображении.")
            return
        
        self.log("Начало анализа выбранного блока 8x8...")
        
        # Анализируем ДКП блока
        self.selected_dct_results = analyze_selected_dct_block(self.selected_block_data)
        
        if self.selected_dct_results is None:
            messagebox.showerror("Ошибка", "Не удалось проанализировать блок.")
            return
        
        # Создаем визуализацию
        dct_fig = create_dct_block_visualization(self.selected_dct_results)
        
        if dct_fig:
            # Очищаем предыдущие графики
            for widget in self.block_analysis_frame.winfo_children():
                widget.destroy()
            
            # Отображаем новый график
            canvas = FigureCanvasTkAgg(dct_fig, master=self.block_analysis_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
            # Обновляем таблицу коэффициентов
            self.update_dct_coefficients_table()
            
            self.log("Анализ блока 8x8 завершен успешно.")
            self.block_notebook.select(1)  # Переходим на вкладку анализа
    
    def update_dct_coefficients_table(self):
        """Обновляет таблицу коэффициентов ДКП"""
        if self.selected_dct_results is None:
            return
        
        dct_matrix = self.selected_dct_results['dct_matrix']
        
        # Очищаем предыдущую таблицу
        for widget in self.block_table_frame.winfo_children():
            widget.destroy()
        
        # Создаем текстовое поле для таблицы
        text_widget = scrolledtext.ScrolledText(self.block_table_frame,
                                              font=('Courier', 9),
                                              wrap=tk.NONE)
        text_widget.pack(fill=tk.BOTH, expand=True)
        
        # Заголовок
        text_widget.insert(tk.END, "Матрица коэффициентов ДКП 8x8:\n")
        text_widget.insert(tk.END, "=" * 70 + "\n\n")
        
        # Коэффициенты ДКП
        text_widget.insert(tk.END, "   " + " ".join([f"{i:>8}" for i in range(8)]) + "\n")
        text_widget.insert(tk.END, "  " + "-" * 73 + "\n")
        
        for i in range(8):
            row_text = f"{i:2}|"
            for j in range(8):
                row_text += f"{dct_matrix[i, j]:>8.2f} "
            text_widget.insert(tk.END, row_text + "\n")
        
        # Зигзаг-сканирование
        zigzag = self.selected_dct_results['zigzag_coeffs']
        text_widget.insert(tk.END, "\n" + "=" * 70 + "\n")
        text_widget.insert(tk.END, "Коэффициенты в порядке зигзаг-сканирования:\n")
        text_widget.insert(tk.END, "-" * 70 + "\n")
        
        for i in range(0, 64, 8):
            row_text = f"{i:2}-{i+7:2}: "
            row_text += " ".join([f"{zigzag[i+j]:>7.2f}" for j in range(8)])
            text_widget.insert(tk.END, row_text + "\n")
        
        # Статистика
        text_widget.insert(tk.END, "\n" + "=" * 70 + "\n")
        text_widget.insert(tk.END, "Статистика коэффициентов ДКП:\n")
        text_widget.insert(tk.END, "-" * 70 + "\n")
        text_widget.insert(tk.END, f"DC компонент (0,0): {dct_matrix[0, 0]:.2f}\n")
        text_widget.insert(tk.END, f"Сумма AC коэффициентов: {np.sum(np.abs(dct_matrix[1:, 1:])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в низких частотах: {np.sum(np.abs(zigzag[1:11])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в средних частотах: {np.sum(np.abs(zigzag[11:36])):.2f}\n")
        text_widget.insert(tk.END, f"Энергия в высоких частотах: {np.sum(np.abs(zigzag[36:])):.2f}\n")
        
        text_widget.config(state='disabled')
    
    def select_block_manual(self):
        """Выбор блока по ручному вводу координат"""
        try:
            x = int(self.x_entry.get())
            y = int(self.y_entry.get())
            
            if self.gray is None:
                messagebox.showerror("Ошибка", "Изображение не загружено.")
                return
            
            # Проверяем границы
            if x < 0 or y < 0 or x + 8 > self.gray.shape[1] or y + 8 > self.gray.shape[0]:
                messagebox.showerror("Ошибка", "Координаты выходят за границы изображения.")
                return
            
            # Выбираем блок
            block = self.gray[y:y+8, x:x+8]
            self.on_block_selected(x, y, block)
            
            # Обновляем визуальное выделение
            if self.block_selector and hasattr(self.block_selector, 'rect_selector'):
                self.block_selector.rect_selector.extents = (x, x+8, y, y+8)
                self.ax_block_select.figure.canvas.draw_idle()
            
            self.log(f"Блок выбран по координатам: X={x}, Y={y} (ручной ввод)")
            
        except ValueError:
            messagebox.showerror("Ошибка", "Введите корректные числовые координаты.")
    
    def reset_block_selection(self):
        """Сброс выбора блока"""
        self.selected_block_coords = None
        self.selected_block_data = None
        self.selected_dct_results = None
        
        # Сбрасываем координаты
        self.coords_text.config(state='normal')
        self.coords_text.delete(1.0, tk.END)
        self.coords_text.insert(tk.END, "Блок не выбран")
        self.coords_text.config(state='disabled')
        
        # Сбрасываем таблицу значений
        self.block_values_text.config(state='normal')
        self.block_values_text.delete(1.0, tk.END)
        self.block_values_text.insert(tk.END, "Загрузите блок для отображения значений")
        self.block_values_text.config(state='disabled')
        
        # Сбрасываем визуальное выделение
        if self.block_selector and hasattr(self.block_selector, 'rect_selector'):
            self.block_selector.rect_selector.extents = (0, 0, 0, 0)
            self.ax_block_select.figure.canvas.draw_idle()
        
        self.log("Выбор блока сброшен.")

if __name__ == "__main__":
    root = tk.Tk()
    app = AdvancedImageAnalyzerWithLoading(root)
    root.mainloop()

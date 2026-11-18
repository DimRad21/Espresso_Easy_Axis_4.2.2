import numpy as np
import espressomd
import espressomd.io.writer.vtf
import espressomd.checkpointing

espressomd.assert_features(['DIPOLES', 'DP3M', 'LENNARD_JONES', 'ROTATION'])

from espressomd import thermostat
import vtk
import os
from espressomd.observables import MagneticDipoleMoment
import espressomd.magnetostatics
from espressomd.magnetostatics import DipolarP3M
import time
import signal
import sys
import tqdm

# --- ЗАДАНИЕ ПАРАМЕТРОВ НАПРЯМУЮ В КОДЕ ---
N = 100
phi = 0.125
dip_lambda = 1.0
sigma_ani = 10.0
ALPHA_P = 2.0  # Значение alphaP
job_id = 0     # Идентификатор задачи (если нужен для имен файлов/путей)

# --- Обработка сигналов ---
def save_and_exit(signum, frame, checkpoint_obj=None):
    print(f"\n[!] Получен сигнал {signum}. Экстренное сохранение...")
    if checkpoint_obj is not None:
        checkpoint_obj.save(checkpoint_index=0)
        print("Состояние сохранено.")
    sys.exit(0)

# --- Физические параметры ---
lj_sigma = 1.0
lj_epsilon = 1.0
lj_cut = 2.**(1./6.) * lj_sigma
mu_0 = 1.0
kT = 1.0

alphas = [ALPHA_P]
dipm = np.sqrt(dip_lambda * 4 * np.pi * lj_sigma**3. * kT / mu_0)
inertia = [0.0870494090326453, 0.0870494090326453, 0.0870494090326453]
q = 84
chi_L = 8. * dip_lambda * phi
rtype = 0
gamma = 1.0
dt = 0.0001

box_size = (N * np.pi * 4./3. * (lj_sigma / 2.)**3. / phi)**(1./3.)
density = 6 * 10 / np.pi * phi / lj_sigma**3

# --- ФОРМАТИРОВАНИЕ ИМЕН ---
str_alpha = f"{ALPHA_P:.1f}"
str_chi = f"{chi_L:.2f}"
str_phi = f"{phi:.3f}"
str_lambda = f"{dip_lambda:.1f}"
str_sigma = f"{sigma_ani:.1f}"

# Генерируем уникальный сид
seed_value = int(time.time()) + job_id * 1000 + int(ALPHA_P * 100)
str_seed = str(seed_value) # Строка для имен файлов

checkpoint_dir = f'Results_of_sim/checkpoints/sigma_{str_sigma}_alphaP_{str_alpha}_chi_{str_chi}_N_{N}_job_{job_id}'
os.makedirs(checkpoint_dir, exist_ok=True)

print(f"\n{'='*60}")
print(f"Job ID: {job_id}")
print(f"AlphaP: {str_alpha}")
print(f"Checkpoint dir: {checkpoint_dir}")
print(f"{'='*60}\n")

def sanitize_filename(name_str):
    return name_str.replace('.', 'p').replace('-', 'm').replace(' ', '_')

safe_alpha = sanitize_filename(str_alpha)
safe_job_id = sanitize_filename(str(job_id))

checkpoint_id = f"mag_sim_alpha_{safe_alpha}_job_{safe_job_id}"
checkpoint_path = f'Results_of_sim/checkpoints/sigma_{str_sigma}_alphaP_{safe_alpha}_chi_{str_chi}_N_{N}_phi_{str_phi}_lambda_{str_lambda}_job_{safe_job_id}'

checkpoint = espressomd.checkpointing.Checkpoint(
    checkpoint_id=checkpoint_id,
    checkpoint_path=checkpoint_path
)

system = None
step = 0
current_loop_step = 0

M_z_sq = []
M_y_sq = []
M_x_sq = []

M_z_list = []
M_y_list = []
M_x_list = []
energies = []

checkpoint.register("system", "step", "current_loop_step", 
                    "M_z_sq", "M_y_sq", "M_x_sq", 
                    "M_z_list", "M_y_list", "M_x_list", "energies")

# --- Функция записи VTK ---
def write_vtk_file(s, fname):
    fname = fname + ".vtk"
    ugrid_l = vtk.vtkUnstructuredGrid()

    points = vtk.vtkPoints()
    moments = vtk.vtkDoubleArray()
    moments.SetNumberOfComponents(3)
    moments.SetName("mag_moments")

    easy_axes = vtk.vtkDoubleArray()
    easy_axes.SetNumberOfComponents(3)
    easy_axes.SetName("easy_axes")

    for p in s.part:
        px, py, pz = p.pos_folded
        points.InsertNextPoint(px, py, pz)
        mx, my, mz = p.dip
        moments.InsertNextTuple3(mx, my, mz)
        ex, ey, ez = p.easy_axis
        easy_axes.InsertNextTuple3(ex, ey, ez)

    ugrid_l.SetPoints(points)
    point_data = ugrid_l.GetPointData()
    point_data.AddArray(moments)
    point_data.AddArray(easy_axes)

    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(fname)
    writer.SetInputData(ugrid_l)
    writer.Write()

# --- ЗАГРУЗКА ИЛИ СОЗДАНИЕ СИСТЕМЫ ---
checkpoint_exists = checkpoint.has_checkpoints()

if checkpoint_exists:
    print(f"--- Загрузка существующего чекпоинта для alpha={str_alpha}, job={job_id}... ---")
    try:
        checkpoint.load()
        print(f"--- Успешно загружено: loop_step={current_loop_step} ---")
        print(f"--- Накоплено {len(M_z_sq)} измерений ---")
    except Exception as e:
        print(f"Ошибка загрузки чекпоинта: {e}")
        checkpoint_exists = False

if not checkpoint_exists:
    print(f"--- Создание новой системы для alpha={str_alpha}, job={job_id}... ---")
    seed_value = int(time.time()) + job_id * 1000 + int(ALPHA_P * 100)
    np.random.seed(seed_value)
    
    system = espressomd.System(box_l=(box_size, box_size, box_size)) 
    system.time_step = dt
    system.periodicity = [True, True, True]
    
    system.non_bonded_inter[0,0].lennard_jones.set_params(
        epsilon=lj_epsilon, sigma=lj_sigma, cutoff=lj_cut, shift="auto"
    )
    
    dip_zeta = np.random.random((N,1)) * 2. * np.pi
    dip_cos_omega = 2*np.random.random((N,1)) - 1
    dip_sin_omega = np.sin(np.arccos(dip_cos_omega))
    dip = np.hstack((dip_sin_omega * np.cos(dip_zeta), dip_sin_omega * np.sin(dip_zeta), dip_cos_omega))
    
    easy_psi = np.random.random((N,1)) * 2. * np.pi
    easy_cos_xsi = 2*np.random.random((N,1)) - 1
    easy_sin_xsi = np.sin(np.arccos(easy_cos_xsi))
    easy = np.hstack((easy_sin_xsi * np.cos(easy_psi), easy_sin_xsi * np.sin(easy_psi), easy_cos_xsi))
    
    for i in range(N):
        system.part.add(
            id=i, type=rtype, pos=np.random.random(3), 
            fix=[True, True, True], rotation=[False, False, False], 
            dip=dip[i].tolist(), easy_axis=[0,0,1], 
            sigma_m=sigma_ani
        )
    
    mass = 1.0
    f_max = 0.01 * lj_sigma * mass / system.time_step**2
    system.integrator.set_steepest_descent(f_max=f_max, gamma=0.1, max_displacement=0.05)
    system.integrator.run(100)
    
    system.integrator.set_vv()
    system.thermostat.set_langevin(kT=kT, gamma=gamma, seed=int(str_seed))
    system.cell_system.skin = 0.8
    
    system.actors.add(DipolarP3M(prefactor=dip_lambda, accuracy=1E-4))
    
    print("Equilibration...")
    for _ in tqdm.trange(10):
        system.integrator.run(100)
    
    M_z_sq, M_y_sq, M_x_sq = [], [], []
    M_z_list, M_y_list, M_x_list = [], [], []
    energies = []
    current_loop_step = 0
    checkpoint.save(checkpoint_index=0)

signal.signal(signal.SIGINT, lambda s, f: save_and_exit(s, f, checkpoint))
signal.signal(signal.SIGTERM, lambda s, f: save_and_exit(s, f, checkpoint))

# --- Директории сохранения результатов ---
folder_name = f'Results_of_sim/MP_Dip_iter_Pol_data_sigma_{str_sigma}_alphaP_{str_alpha}_chi_{str_chi}_phi_{str_phi}_lambda_{str_lambda}_kt_{kT}_q_{q}'
os.makedirs(folder_name, exist_ok=True)

vtk_folder = os.path.join(folder_name, "vtk_frames")
os.makedirs(vtk_folder, exist_ok=True)

# Включение магнитного поля
H_field = [0, 0, ALPHA_P]
H_constraint = espressomd.constraints.HomogeneousMagneticField(H=H_field)
system.constraints.add(H_constraint)

loops_m = 500
start_time = time.time()
max_seconds = 19 * 3600  
save_interval = 3600  
last_save_time = start_time

def write_current_results():
    if len(M_z_sq) == 0: return
    
    avg_M_x_sq = np.mean(M_x_sq)
    avg_M_y_sq = np.mean(M_y_sq)
    avg_M_z_sq = np.mean(M_z_sq)
    
    V = system.volume()
    chi_x_calc = (mu_0 * avg_M_x_sq) / (V * kT)
    chi_y_calc = (mu_0 * avg_M_y_sq) / (V * kT)
    chi_z_calc = (mu_0 * avg_M_z_sq) / (V * kT)
    
    avg_m_x = np.mean(M_x_list) / N
    avg_m_y = np.mean(M_y_list) / N
    avg_m_z = np.mean(M_z_list) / N
    
    output_file = f"{folder_name}/Pol_sigma_{str_sigma}_alphaP_{str_alpha}_chi_{str_chi}_phi_{str_phi}_lambda_{str_lambda}_kt_{kT}_q_{q}_seed_{str_seed}.txt"
    
    file_exists = os.path.isfile(output_file) and os.path.getsize(output_file) > 0
    
    with open(output_file, "a") as f:
        if not file_exists:
            f.write(f"# alphaP M_x M_y M_z chi_x chi_y chi_z job_id\n")
        
        f.write(f"{ALPHA_P} {avg_m_x} {avg_m_y} {avg_m_z} {chi_x_calc} {chi_y_calc} {chi_z_calc} {job_id}\n")

print(f"\nНачало сэмплирования для alpha={str_alpha}. Запись VTK каждые 20 шагов.")

with tqdm.tqdm(total=loops_m, initial=current_loop_step, desc=f"Alpha {str_alpha}") as pbar:
    for i in range(current_loop_step, loops_m):
        current_time = time.time()
        
        if current_time - start_time > max_seconds:
            print(f"\n[!] Лимит времени. Сохранение...")
            current_loop_step = i
            write_current_results()
            checkpoint.save(checkpoint_index=0)
            
            final_vtk_path = os.path.join(folder_name, f'Dip_Dip_iter_Pol_data_sigma_{str_sigma}_alphaP_{str_alpha}_chi_{str_chi}_phi_{str_phi}_lambda_{str_lambda}_kt_{kT}_q_{q}_seed_{str_seed}')
            write_vtk_file(system, final_vtk_path)
            sys.exit(0)
        
        if current_time - last_save_time > save_interval:
            current_loop_step = i
            write_current_results()
            checkpoint.save(checkpoint_index=0)
            last_save_time = current_time
        
        system.integrator.run(1000)
        
        dipm_tot_calc = MagneticDipoleMoment(ids=[p.id for p in system.part])
        M_total = dipm_tot_calc.calculate()
        
        M_x_list.append(M_total[0])
        M_y_list.append(M_total[1])
        M_z_list.append(M_total[2])
        
        M_x_sq.append(M_total[0]**2)
        M_y_sq.append(M_total[1]**2)
        M_z_sq.append(M_total[2]**2)
        
        energies.append(system.analysis.energy()['total'])
        
        if i % 20 == 0:
            vtk_filename = os.path.join(vtk_folder, f'frame_step_{i}')
            write_vtk_file(system, vtk_filename)
            print(f"\n[*] Сохранен промежуточный кадр: {vtk_filename}.vtk")
        
        pbar.update(1)
        pbar.set_postfix({'M_z/N': f'{(M_total[2]/N):.4f}', 'step': i})

# --- ФИНАЛЬНЫЙ РАСЧЕТ И ЗАПИСЬ ---
write_current_results()

curve_file = f"{folder_name}/magnetization_curve_alpha_{str_alpha}.txt"
np.savetxt(curve_file, 
           np.column_stack((range(len(M_z_list)), np.array(M_x_list)/N, np.array(M_y_list)/N, np.array(M_z_list)/N)),
           header="step M_x M_y M_z",
           fmt='%d %.6f %.6f %.6f')

if energies:
    E = energies[-1]
else:
    E = system.analysis.energy()['total']

E_str = f"{E:.6f}".replace('.', 'p').replace('-', 'm')

# --- СОХРАНЕНИЕ ФИНАЛЬНОЙ КОНФИГУРАЦИИ ОТДЕЛЬНО В КООРЕНЬ ПАПКИ ---
final_vtk_path = os.path.join(folder_name, f'Dip_Dip_iter_Pol_data_sigma_{str_sigma}_alphaP_{str_alpha}_chi_{str_chi}_phi_{str_phi}_lambda_{str_lambda}_kt_{kT}_q_{q}_seed_{str_seed}')
write_vtk_file(system, final_vtk_path)
print(f"\n[*] Сохранена ФИНАЛЬНАЯ конфигурация: {final_vtk_path}.vtk")

system.constraints.clear()
checkpoint.save(checkpoint_index=0)
print("\nСимуляция успешно завершена! Все файлы VTK и текстовые результаты сохранены.")
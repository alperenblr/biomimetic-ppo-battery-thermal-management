import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import glob, os
from collections import deque
from scipy.io import loadmat
from stable_baselines3 import PPO

# --- 1. DATASET ---
def load_dataset():
    path = r'C:\Users\Alperen\arastirmaprojesi\dataset\alldata'
    files = glob.glob(os.path.join(path, '*.mat'))
    data_pool = []
    for f in files[:10]:
        try:
            mat = loadmat(f)['data'][0][0]
            for s in mat['step'][0]:
                if s['type'][0] == 'discharge':
                    curr = s['current'][0][0].flatten()
                    if len(curr) > 100 and np.mean(curr) > 5:
                        data_pool.append(curr)
        except: continue
    if data_pool: return np.concatenate(data_pool)
    return np.abs(np.random.normal(25, 15, 100000))

REAL_CURRENT_DATA = load_dataset()

# --- 2. ORTAM (BATTERY ENV V51 - PPO AYRIK VERSİYON) ---
class BatteryEnvV51(gym.Env):
    def __init__(self, mode='train', scenario='mixed', custom_temp=None):
        super().__init__()
        self.mode = mode
        self.scenario = scenario
        self.custom_temp = custom_temp
        
        # PPO İçin Ayrık (Discrete) Kontrol
        self.action_space = spaces.Discrete(4)
        
        self.observation_space = spaces.Box(
            low=np.array([-3, -20, 0, 0, 0, -3, -5, -10, 0, -30], dtype=np.float32),
            high=np.array([1, 60, 10, 2, 1, 1, 2, 10, 2, 30], dtype=np.float32)
        )
        
        self.max_idx = len(REAL_CURRENT_DATA) - 1
        self.energy_window = deque(maxlen=20)
        
        if self.scenario == 'parking':
            self.test_loads = np.zeros(5000)
        else:
            np.random.seed(42)
            start = np.random.randint(0, self.max_idx - 5000)
            self.test_loads = REAL_CURRENT_DATA[start:start+5000]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: np.random.seed(seed)
        
        self.step_n = 0
        self.energy_window.clear()
        for _ in range(20): self.energy_window.append(0.0)
        
        if self.mode == 'train':
            start_t = np.random.uniform(-15, 35)
            self.current_scenario = 'parking' if np.random.rand() < 0.5 else 'driving'
            self.ambient = np.random.uniform(-20, 40)
        else:
            if isinstance(self.custom_temp, (list, tuple)):
                start_t = self.custom_temp[0] 
                self.ambient = start_t
            else:
                start_t = self.custom_temp if self.custom_temp is not None else 25.0
                self.ambient = start_t
                
            self.current_scenario = self.scenario
            
        self.cells = np.random.normal(start_t, 0.1, 16)
        self.prev_temp = np.mean(self.cells)
        
        if self.current_scenario == 'driving':
            if self.mode == 'train':
                self.data_idx = np.random.randint(0, self.max_idx)
                self.current_load = REAL_CURRENT_DATA[self.data_idx]
            else:
                self.current_load = self.test_loads[0]
            self.target_temp = 25.0
        else:
            self.current_load = 0.0
            self.target_temp = 15.0 

        self.soh = 1.0
        self.soc = 1.0
        
        self.history = {'temp': [], 'soh': [], 'energy': []}
        return self._get_obs(), {}

    def _get_obs(self):
        t_avg = np.mean(self.cells)
        return np.array([
            (t_avg - 25)/20, np.max(self.cells), np.std(self.cells),
            self.current_load/100, self.soc, (self.ambient - 25)/20,
            (self.soh - 0.95) / 0.05,  
            (t_avg - self.prev_temp)*10, np.mean(self.energy_window),
            t_avg - self.target_temp
        ], dtype=np.float32)

    def step(self, action):
        # DİNAMİK HAVA (GÜNDÜZ/GECE DÖNGÜSÜ)
        if self.mode == 'test' and isinstance(self.custom_temp, (list, tuple)):
            t_min, t_max = self.custom_temp
            progress = self.step_n / 5000.0
            amp = (t_max - t_min) / 2.0
            mid = (t_max + t_min) / 2.0
            self.ambient = mid - amp * np.cos(progress * 2 * np.pi)

        if self.mode == 'test':
            if self.step_n >= len(self.test_loads):
                return self._get_obs(), 0, True, False, {}
            self.current_load = self.test_loads[self.step_n]
        elif self.current_scenario == 'driving':
            self.data_idx = (self.data_idx + 1) % self.max_idx
            self.current_load = REAL_CURRENT_DATA[self.data_idx]
        
        self.prev_temp = np.mean(self.cells)
        t_avg = np.mean(self.cells)
        
        r_factor = 1.0
        if t_avg < 10: r_factor = 1.0 + (10 - t_avg) * 0.2 
        r_int = 0.002 * (1 + (1-self.soh)*0.5) * r_factor
        heat_gen = (self.current_load**2) * r_int * 0.001
        
        cool = 0.0; heat_pwr = 0.0; cost = 0.0
        if action == 1: cool = 3.0; cost = 0.5
        elif action == 2: cool = 7.0; cost = 1.5
        elif action == 3: heat_pwr = 6.0; cost = 1.0 
        
        total_thermal = heat_pwr - cool
        self.cells += (self.ambient - self.cells)*0.03 + heat_gen*np.random.normal(1,0.05,16) + total_thermal*0.15
        
        t_max = np.max(self.cells)
        t_min = np.min(self.cells)
        
        high_stress = 0.0
        if t_max > 25: high_stress = np.exp(0.08*(t_max-25)) - 1.0
        freeze_stress = 0.0
        if t_min < 0: freeze_stress = abs(t_min) * 0.2 
        plating_stress = 0.0
        if t_min < 10 and self.current_load > 1.0: plating_stress = (10 - t_min) * (self.current_load / 50.0)
            
        base_degradation = 0.000002
        total_stress = 1.0 + high_stress + freeze_stress + plating_stress
        
        self.soh -= base_degradation * total_stress
        
        self.soc = max(0.0, self.soc - 0.0001 * (self.current_load + cost*5))
        self.energy_window.append(cost) 
        
        self.history['temp'].append(t_avg)
        self.history['soh'].append(self.soh*100)
        self.history['energy'].append(cost)
        
        self.step_n += 1
        
        reward = 0.0
        dist = t_avg - self.target_temp
        if abs(dist) < 1.0: reward += 2.0
        else: reward -= abs(dist) * 0.5
        
        if 22.0 < t_avg < 28.0 and action != 0: reward -= 5.0 
        if t_avg < 0.0 and action == 3: reward += 10.0
        reward -= cost * 0.5
        
        done = self.step_n > 300 if self.mode == 'train' else False
        return self._get_obs(), reward, done, False, {}

# --- 3. TEST VE GRAFİK ÇIKTISI ---
def run_scenario_ppo(scenario, temp_range, title, ax_row, model):
    env_ai = BatteryEnvV51(mode='test', scenario=scenario, custom_temp=temp_range)
    env_cl = BatteryEnvV51(mode='test', scenario=scenario, custom_temp=temp_range)
    
    obs, _ = env_ai.reset(seed=100)
    env_cl.reset(seed=100)
    
    for _ in range(5000):
        t = np.mean(env_cl.cells)
        
        # Parkta Termostat TAMAMEN PASİF
        if scenario == 'parking': 
            a_c = 0 
        else:
            if t < 10: a_c = 3
            elif t > 28: a_c = 2
            elif t > 26: a_c = 1
            else: a_c = 0
            
        env_cl.step(a_c)
        
        a_ai, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, _ = env_ai.step(a_ai)
        
    # Grafikler
    ax_row[0].plot(env_cl.history['soh'], 'r--', label='Klasik Termostat')
    ax_row[0].plot(env_ai.history['soh'], 'g', label='Biyomimetik PPO')
    ax_row[0].set_title(f"{title} - SOH (%)")
    ax_row[0].set_ylim([95.5, 100.2]) 
    ax_row[0].legend()
    
    soh_ai = env_ai.history['soh'][-1]
    soh_cl = env_cl.history['soh'][-1]
    ax_row[0].text(0, min(soh_ai, soh_cl), f"PPO: {soh_ai:.2f}%\nKlasik: {soh_cl:.2f}%", 
                   bbox=dict(facecolor='white', alpha=0.8))

    ax_row[1].plot(np.cumsum(env_cl.history['energy']), 'r--', label='Klasik Termostat')
    ax_row[1].plot(np.cumsum(env_ai.history['energy']), 'g', label='Biyomimetik PPO')
    ax_row[1].set_title(f"{title} - Toplam Enerji Harcaması")
    ax_row[1].legend()

# Ana Çalıştırma
print("Önceden Eğitilmiş PPO Modeli Yükleniyor ve Testler Başlıyor...")

fig, axs = plt.subplots(4, 2, figsize=(16, 22))
plt.subplots_adjust(hspace=0.3)
fig.suptitle("PPO vs KLASİK KONTROLCÜ - DİNAMİK ZORLUK TESTİ (500K)", color='green', fontsize=18, fontweight='bold')

# Önceden eğitilmiş modeli yükle (Dizinde FINAL_PPO_500K.zip olmalı)
loaded_ppo_model = PPO.load("FINAL_PPO_500K")

run_scenario_ppo('parking', (-20.0, -10.0), "1. PARK (Gece Ayazı: -20°C / -10°C Arası)", axs[0, :], loaded_ppo_model)
run_scenario_ppo('parking', (22.0, 32.0), "2. PARK (Öğle Sıcağı: 22°C / 32°C Arası)", axs[1, :], loaded_ppo_model)
run_scenario_ppo('driving', (-10.0, 0.0), "3. SÜRÜŞ (Kış Tipi: -10°C / 0°C Arası)", axs[2, :], loaded_ppo_model)
run_scenario_ppo('driving', (20.0, 30.0), "4. SÜRÜŞ (Yaz Tipi: 20°C / 30°C Arası)", axs[3, :], loaded_ppo_model)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])

# Yüksek çözünürlüklü makale PNG'si kaydetme komutu (show'dan ÖNCE)
plt.savefig("Test_Sonuclari_Grafik.png", dpi=300, bbox_inches='tight', format='png')
print("Grafik başarıyla 'Test_Sonuclari_Grafik.png' adıyla kaydedildi!")

plt.show()

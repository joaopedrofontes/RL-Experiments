import os
import matplotlib.pyplot as plt

def generate_and_save_plots(results, env_name, algo_name, base_path="plots"):
    save_path = os.path.join(base_path, env_name, algo_name)
    os.makedirs(save_path, exist_ok=True)
    
    lr_values, lr_results = results["learning_rate"]
    epsilon_results = results["epsilon"]
    episodes_values, episodes_results = results["episodes"]
    
    exploration_labels = ["Gradual", "Rápido", "Ganancioso"]
    
    plot_configs = {
        "TAXA_APRENDIZADO": (lr_values, lr_results, "Impacto da Taxa de Aprendizado", "Learning Rate", True),
        "TAXA_EXPLORACAO": (exploration_labels, epsilon_results, "Impacto da Estratégia de Exploração", "Configuração", False),
        "NUM_EPISODIOS": (episodes_values, episodes_results, "Impacto do Número de Episódios", "Episódios", False)
    }

    for filename, (x_data, y_data, title, xlabel, use_log_scale) in plot_configs.items():
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(x_data, y_data, marker="o", linestyle="--")
        ax.set_title(f"{title}\n({env_name} - {algo_name})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Recompensa Média Final")
        if use_log_scale:
            ax.set_xscale('log')
        ax.grid(True)
        fig.tight_layout()
        plt.savefig(os.path.join(save_path, f"{filename}.png"))
        plt.close(fig)

    print(f"Gráficos salvos em: {save_path}")

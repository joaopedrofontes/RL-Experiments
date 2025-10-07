import seaborn as sns
from training import train_q_learning, train_sarsa
from utils import generate_and_save_plots


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")

    PARAMS_DEFAULT = {
        "learning_rate": 0.1,
        "discount_factor": 0.99,
        "start_epsilon": 1.0,
        "min_epsilon": 0.05,
        "epsilon_decay": 0.9999,
        "n_episodes": 20_000 
    }

    LR_VALUES = [0.01, 0.1, 0.5]
    EPSILON_SETS = [
        {"start_epsilon": 1.0, "min_epsilon": 0.1, "epsilon_decay": 0.9999},
        {"start_epsilon": 1.0, "min_epsilon": 0.01, "epsilon_decay": 0.9995},
        {"start_epsilon": 0.5, "min_epsilon": 0.1, "epsilon_decay": 0.999},
    ]
    EPISODES_VALUES = [10_000, 20_000, 50_000]

    ENVIRONMENTS = ["Blackjack-v1", "CliffWalking-v1", "FrozenLake-v1", "Taxi-v3"]
    ALGORITHMS = {
        "QLEARNING": train_q_learning,
        "SARSA": train_sarsa
    }

    for env_name in ENVIRONMENTS:
        for algo_name, train_function in ALGORITHMS.items():
            print(f"\n{'='*50}\nIniciando testes para: {env_name} com {algo_name}\n{'='*50}")
            
            lr_res = [train_function(env_name, {**PARAMS_DEFAULT, "learning_rate": lr}) for lr in LR_VALUES]
            eps_res = [train_function(env_name, {**PARAMS_DEFAULT, **eps}) for eps in EPSILON_SETS]
            ep_res = [train_function(env_name, {**PARAMS_DEFAULT, "n_episodes": ep}) for ep in EPISODES_VALUES]
            
            results = {
                "learning_rate": (LR_VALUES, lr_res),
                "epsilon": eps_res,
                "episodes": (EPISODES_VALUES, ep_res),
            }
            
            generate_and_save_plots(results, env_name, algo_name)

    print("\n\nTodos os experimentos foram concluídos e os gráficos foram salvos!")

import numpy as np
from scipy import stats
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D


def animate_contact_network(df, filename="contact_network.gif", fps=2):
    """
    Creates a GIF animation of node 0's contact network, and there is one \
    frame per turnover that occurs

    Parameters
    ----------
    df : pandas.DataFrame
        The output of contact_simulation \
        (columns: id, start_contact, end_contact)
    filename : str
        Output GIF path
    fps : float
        Frames shown per second
    """
    # extract the data from df from contact_simulation
    ids = df["id"].to_numpy()
    start_times = df["start_contact"].to_numpy()
    end_times = df["end_contact"].to_numpy()

    # place nodes in a spiral around node 0
    k = ids - 1
    angles = k * np.pi * (3 - np.sqrt(5))
    radii = 0.25 + 0.75 * np.sqrt(k / max(k.max(), 1))
    pos = {node: (r * np.cos(a), r * np.sin(a))
           for node, r, a in zip(ids, radii, angles)}
    pos[0] = (0.0, 0.0)

    # identify start_times for turnovers and where frames occur
    turnovers = np.sort(start_times[start_times > 0.0])
    frames = np.concatenate(([0.0], turnovers))

    # set figure size
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)

    # draw one frame
    def draw(frame):
        t = frames[frame]
        ax.clear()

        # identify active contacts of node 0
        active = (start_times <= t) & (t < end_times)

        # build graph with all current and and past contacts
        G = nx.Graph()
        G.add_node(0)
        colors = ["tab:orange"]
        for i in np.where(start_times <= t)[0]:
            G.add_node(ids[i])
            if active[i]:
                # add edges for active contacts
                G.add_edge(0, ids[i])
            if start_times[i] == t and t > 0.0:
                # change color of new contacts to green
                colors.append("tab:green")
            elif active[i]:
                # change color of active contacts to blue
                colors.append("tab:blue")
            elif end_times[i] == t:
                # change color of removed contact to red
                colors.append("tab:red")
            else:
                # change color of old contacts to gray
                colors.append("lightgray")

        # shrink graph and drop labels to fit when necessary
        crowded = G.order() > 50
        nx.draw_networkx(G, pos=pos, ax=ax, with_labels=not crowded,
                         node_size=50 if crowded else 600, width=2,
                         node_color=colors)

        # fixed axes so nodes are constant between frames
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")

        label = ("start" if frame == 0
                 else f"turnover{frame} of {len(turnovers)}")
        ax.set_title(f"Contact network of node 0   t = {t:.2f}   ({label})")

    # animate all the frames and save file
    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    anim.save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return filename


def animate_infection_network(df, filename="infection_network.gif", fps=2):
    """
    Creates a GIF animation of node 0's infection spreading through \
    its contact network, and there is one frame every turnover and at \
    every infection time. Nodes are green if healthy and red if infected.

    Parameters
    ----------
    df : pandas.DataFrame
        The output of contact_simulation \
        (columns: id, start_contact, end_contact, is_inf, inf_time)
    filename : str
        Output GIF path
    fps : float
        Frames shown per second
    """
    # extract the data from df from contact_simulation
    ids = df["id"].to_numpy()
    start_times = df["start_contact"].to_numpy()
    end_times = df["end_contact"].to_numpy()
    is_inf = df["is_inf"].to_numpy(dtype=bool)
    inf_times = df["inf_time"].to_numpy(dtype=float)

    # define node colors: (infected, active connection) -> color
    colors = {(False, True): "tab:green", (False, False): "#b9e2c0",
              (True, True): "tab:red", (True, False): "#f4b6b3"}

    # place nodes in a spiral around node 0
    k = ids - 1
    angles = k * np.pi * (3 - np.sqrt(5))
    radii = 0.25 + 0.75 * np.sqrt(k / max(k.max(), 1))
    pos = {node: (r * np.cos(a), r * np.sin(a))
           for node, r, a in zip(ids, radii, angles)}
    pos[0] = (0.0, 0.0)

    # identify start_times for turnovers and where frames occur
    turnovers = start_times[start_times > 0.0]
    frames = np.unique(np.concatenate(([0.0], turnovers, inf_times[is_inf])))

    # set figure size
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)

    # draw one frame
    def draw(frame):
        t = frames[frame]
        ax.clear()

        # identify existing, active, and infected nodes
        exist = start_times <= t
        active = exist & (t < end_times)
        infected = is_inf & (inf_times <= t)

        # build graph with all current and and past contacts
        G = nx.Graph()
        G.add_node(0)
        node_colors = [colors[(True, True)]]
        for i in np.where(exist)[0]:
            G.add_node(ids[i])
            if active[i]:
                G.add_edge(0, ids[i])
            node_colors.append(colors[(bool(infected[i]), bool(active[i]))])

        # shrink graph and drop labels to fit when necessary
        crowded = G.order() > 50
        nx.draw_networkx(G, pos=pos, ax=ax, with_labels=not crowded,
                         node_size=50 if crowded else 600, width=2,
                         node_color=node_colors)

        # fixed axes so nodes are constant between frames
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")

        label = ("start" if frame == 0
                 else f"event {frame} of {len(frames) - 1}")
        ax.set_title(f"Infection from node 0    t = {t:.2f}  ({label})\n"
                     f"infected contacts so far: {int(infected.sum())}")

    # animate all the frames and save file
    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    anim.save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return filename


def plot_b_vs_R(b_vals, R_vals, R=None, b=None, filename='b_vs_R.png'):
    """
    Creates a scatter plot of the infectiousness tuning parameter b vs the \
    observed reproduction number R from a simultion with that b value. If R \
    and b are provided, plots a red dot at that point, representing the \
    desired R value and corresponding estimated b value.

    Parameters
    ----------
    b_vals : list
        List of b values to plot
    R_vals : list
        List of R values to plot
    R : float (optional)
        Reproduction number to plot as a red dot. Defaults to None, in which \
        case the red dot is not plotted.
    b : float (optional)
        b value estimated from R, to plot as the other coordinate of the red \
        dot. Defaults to None, in which case the red dot is not plotted.
    filename : str
        Path to save plot to
    """

    plt.scatter(b_vals, R_vals)
    plt.xlabel('Infectiousness tuning parameter (b)')
    plt.ylabel('Reproduction number (R)')
    if (R is not None) and (b is not None):
        plt.vlines(x=b, ymin=0, ymax=R, linestyle='--', color='k', alpha=0.3)
        plt.hlines(y=R, xmin=0, xmax=b, linestyle='--', color='k', alpha=0.3)
        plt.scatter(b, R, color='red')
    plt.savefig(filename)
    plt.close()

    return filename


def plot_inf_time_hist(df, alpha=None, beta=None, filename="inf_hist.png"):
    """
    Creates a histogram of all infection times in df. If alpha and beta are \
    provided, plots a gamma distribution with those parameters over the \
    histogram.

    Parameters
    ----------
    df : pandas.DataFrame
        The output of sim_N_index_cases (columns: index_case_id, contact_id, \
        start_contact, end_contact, is_inf, inf_time)
    alpha : float (optional)
        Shape parameter of gamma distribution pdf to plot over histogram. \
        Defaults to None, in which case the gamma distribution pdf is not \
        plotted.
    beta : float (optional)
        Rate parameter of gamma distribution pdf to plot over histogram. \
        Defaults to None, in which case the gamma distribution pdf is not \
        plotted.
    filename : str
        Path to save histogram plot to
    """

    pos_df = df[df['is_inf']]
    plt.hist(pos_df['inf_time'], bins=20, color='skyblue', density=True)

    if (alpha is not None) and (beta is not None):
        x_vals = np.linspace(0, max(df['end_contact']), 100)
        gamma_vals = stats.gamma.pdf(x_vals, a=alpha, scale=1/beta)
        plt.plot(x_vals, gamma_vals, color='tab:blue')
    plt.xlabel('Infection time')
    plt.ylabel('Density')
    plt.title('Infection time histogram')
    plt.savefig(filename)
    plt.close()

    return filename


def plot_inf_time_by_case(df, filename="inf_time_by_case.png"):
    """
    Creates a plot of the new infection times for 10 of the index cases to \
    visualize burstiness. Each horizontal line is one index case and each dot \
    is a new infection caused by that index case.

    Parameters
    ----------
    df : pandas.DataFrame
        The output of sim_N_index_cases (columns: index_case_id, contact_id, \
        start_contact, end_contact, is_inf, inf_time)
    filename : str
        Path to save plot to
    """
    pos_df = df[df['is_inf']]
    N = len(set(pos_df['index_case_id']))
    i_vals = []
    for i in range(N):
        if N > 10:
            if i % int(N/10) == 0:
                plt.axhline(y=i, color='black', alpha=0.3)
                i_vals.append(i)
        else:
            plt.axhline(y=i, color='black', alpha=0.3)
            i_vals.append(i)
    pos_df_filt = pos_df[pos_df['index_case_id'].isin(i_vals)]
    plt.scatter(pos_df_filt['inf_time'], pos_df_filt['index_case_id'])
    plt.yticks(i_vals)

    plt.xlabel('Infection time')
    plt.ylabel('Index case')
    plt.title('Infection times by index case')
    plt.savefig(filename)
    plt.close()

    return filename


def plot_posterior_dist(test_psi,
                        posterior,
                        true_psi=None,
                        filename="posterior_dist.png"):
    """
    Plots the posterior distribution for psi. If true_psi is provided, plots \
    a dashed line at that value.

    Parameters
    ----------
    test_psi : list
        List of psi values to plot the posterior for.
    posterior : list
        List of values of the posterior distribution at each value in test_psi.
    true_psi : float (optional)
        True psi value to plot a dashed line at. Defaults to None, in which \
        case the dashed line is not plotted.
    filename : str
        Path to save plot to
    """
    plt.plot(test_psi, posterior)

    plt.xlabel('Psi')
    plt.ylabel('Posterior density')
    plt.title('Posterior distribution for psi')

    if true_psi is not None:
        plt.axvline(x=true_psi, linestyle='--', color='black', alpha=0.3)

    plt.savefig(filename)
    plt.close()

    return filename

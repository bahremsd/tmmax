from typing import List, Optional, Union

import jax.numpy as jnp
import numpy as np


def plot_material_and_thicknesses(
    _thicknesses: Union[np.ndarray, jnp.ndarray], _material_distribution: List[str], _material_set: List[str], filename: Optional[str] = None
) -> None:
    """
    This function creates a plot that visualizes the material distribution and corresponding
    layer thicknesses in a multilayer thin film structure.

    Arguments:
    _thicknesses : numpy array or jax array
        The thicknesses of each layer in the structure.
    _material_distribution : list of strings
        Indicates which material is in each layer.
    _material_set : list of strings
        The set of materials that can be used during optimization.
    filename : str or None
        The name of the file to save the plot. If None, the plot is displayed instead.

    The function does not return anything. It either shows the plot or saves it as a PNG file.
    """

    import matplotlib.pyplot as plt

    from .plot.stack import plot_stack

    fig, _ = plot_stack(_thicknesses, _material_distribution, material_set=_material_set, thickness_unit=None)
    fig.subplots_adjust(right=0.7)  # Increase space between the plot and the legend

    # If filename is None, display the plot; otherwise, save it as a PNG file
    if filename is None:
        plt.show()
    else:
        plt.savefig(f"{filename}.png", dpi=300)


def plot_layer_distribution(
    _thicknesses: Union[np.ndarray, jnp.ndarray], _distribution: Union[np.ndarray, jnp.ndarray], filename: Optional[str] = None
) -> None:
    """
    Colours the layers of a multilayer thin film structure by a user-given array.

    The function only maps the values in ``_distribution`` to layer colours; it computes no field,
    energy or absorption.

    Args:
        _thicknesses (Union[np.ndarray, jnp.ndarray]): An array of layer thicknesses for the multilayer thin film.
                                                      The length must match the length of _distribution.
        _distribution (Union[np.ndarray, jnp.ndarray]): An array of user-given values corresponding
                                                        to each layer in the multilayer thin film. The length must
                                                        match the length of _thicknesses.
        filename (Optional[str]): If provided, the plot is saved to this filename with a .png extension. If None, the
                                  plot is displayed but not saved.

    Returns:
        None: The function either saves the plot to a file or displays it but does not return any value.
    """

    import matplotlib.pyplot as plt

    from .plot.stack import plot_layer_values

    if len(_thicknesses) != len(_distribution):
        raise ValueError("The length of _thicknesses and _distribution must be equal.")
    fig, _ = plot_layer_values(_thicknesses, _distribution, title="Layer distribution")

    # Save the plot if a filename is provided
    if filename:
        plt.savefig(f"{filename}.png", bbox_inches="tight", pad_inches=0.1)
    else:
        plt.show()

    # Close the plot to free up memory
    plt.close(fig)

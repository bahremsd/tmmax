Theory
======

A plane wave with vacuum wavenumber :math:`k_0 = 2\pi/\lambda` falls on a stack of flat layers with indices :math:`N_j = n_j + i k_j` and thicknesses
:math:`d_j`. The signs are those of :doc:`conventions`.

One medium
----------

The in-plane wavevector :math:`\xi = N_0 \sin\theta_0` is the same everywhere. The normal one is

.. math:: q_j = \sqrt{N_j^2 - \xi^2}, \qquad \cos\theta_j = q_j / N_j ,

and a wave that crosses layer :math:`j` collects the factor :math:`e_j = \exp(i k_0 q_j d_j)`.

One interface
-------------

.. math::

   r^s_{ij} = \frac{q_i - q_j}{q_i + q_j}, \quad t^s_{ij} = \frac{2 q_i}{q_i + q_j}, \qquad
   r^p_{ij} = \frac{N_j^2 q_i - N_i^2 q_j}{N_j^2 q_i + N_i^2 q_j}, \quad t^p_{ij} = \frac{2 N_i N_j q_i}{N_j^2 q_i + N_i^2 q_j} .

Coherent stack
--------------

The transfer matrix connects the forward and backward waves on the two sides,

.. math::

   \begin{pmatrix} 1 \\ r \end{pmatrix} = \frac{1}{t_{01}} \begin{pmatrix} 1 & r_{01} \\ r_{01} & 1 \end{pmatrix}
   \prod_{j=1}^{N} \begin{pmatrix} e_j^{-1} & 0 \\ 0 & e_j \end{pmatrix} \frac{1}{t_{j,j+1}} \begin{pmatrix} 1 & r_{j,j+1} \\ r_{j,j+1} & 1 \end{pmatrix}
   \begin{pmatrix} t \\ 0 \end{pmatrix} .

This is what the functions of version 1.0 compute :cite:`byrnes2020multilayeropticalcalculations`. :math:`e_j^{-1}` grows without limit in a thick metal. The new core starts at the
substrate and adds one interface and one layer at a time. With :math:`\Gamma_j` the reflection amplitude of everything below interface :math:`j`,

.. math:: \Gamma_{j} = \frac{r_{j,j+1} + \Gamma_{j+1}\, e_{j+1}^2}{1 + r_{j,j+1}\, \Gamma_{j+1}\, e_{j+1}^2}, \qquad r = \Gamma_0 ,

and a similar product gives :math:`t`. Only decaying exponentials occur.

Powers
------

.. math::

   R = |r|^2, \qquad T_s = |t|^2 \frac{\mathrm{Re}(q_f)}{\mathrm{Re}(q_0)}, \qquad
   T_p = |t|^2 \frac{\mathrm{Re}(N_f \overline{\cos\theta_f})}{\mathrm{Re}(N_0 \overline{\cos\theta_0})}, \qquad A = 1 - R - T .

Incoherent layers
-----------------

Interference disappears when a layer is much thicker than the coherence length. The coherent groups between such layers are solved as above, and their powers
are combined :cite:`katsidis2002general`. For a thick slab with one coherent group on each side and the single-pass transmission
:math:`P = \exp(-2 k_0\, \mathrm{Im}(q)\, d)`,

.. math:: R = R_{a} + \frac{T_a T_a' P^2 R_b}{1 - R_a' R_b P^2}, \qquad T = \frac{T_a P\, T_b}{1 - R_a' R_b P^2} ,

where a prime marks light from below. Several thick layers use the same rule again and again.

This is a picture of rays. It needs a layer in which the wave travels: thick, and with :math:`|\mathrm{Im}\,q| \ll \mathrm{Re}\,q`. For light from inside a
strongly absorbing layer, or from a layer beyond total reflection, :math:`|r|^2` can be above 1, and then the sum of powers can give ``R > 1``. Byrnes'
``inc_tmm`` gives the same numbers there. Solve such a layer as a coherent one; a metal or an evanescent layer that is thick enough to count as incoherent
lets nothing through anyway.

Gradients
---------

All steps are differentiable, and ``jax.grad`` runs through the recursion. Gradients exist everywhere except exactly at the critical angle, where
:math:`q = 0` has a square-root singularity.

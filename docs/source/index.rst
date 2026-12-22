:html_theme.sidebar_secondary.remove: true

.. title:: GemPy: implicit 3D structural geological modeling

GemPy
=====

.. container:: gp-hero

   .. rst-class:: gp-hero-lead

   Open-source software for implicit 3D structural geological modeling in Python.

   ``GemPy`` is a Python-based, community-driven, **open-source geomodeling library**. It
   builds complex **3D geological models** with folds, fault networks and unconformities
   from an underlying **implicit** approach, and was designed from the ground up to be
   embedded in probabilistic frameworks for uncertainty analysis of the subsurface.

   .. container:: gp-hero-buttons

      .. button-ref:: installation
         :ref-type: doc
         :color: primary

         Install GemPy

      .. button-ref:: sphx_glr_tutorials_first_steps
         :ref-type: ref
         :color: primary
         :outline:

         Build your first model

      .. button-ref:: start_here
         :ref-type: ref
         :color: primary
         :outline:

         Find your reading path

.. image:: ./_images/AlesModel_example.png
   :alt: A 3D geological model built with GemPy
   :class: gp-hero-image

Learn GemPy
-----------

.. container:: gp-video-callout

   .. rst-class:: gp-video-title

   :octicon:`video;1.2em` Watch and type along

   .. grid:: 1 3 3 3
      :gutter: 3

      .. grid-item-card:: 1. Your first model
         :img-top: /tutorials/a_getting_started/images/thumb/sphx_glr_video_tutorial_model_1_thumb.png
         :link: sphx_glr_tutorials_a_getting_started_video_tutorial_model_1.py
         :link-type: ref

         Layers, step by step.

      .. grid-item-card:: 2. Faults
         :img-top: /tutorials/a_getting_started/images/thumb/sphx_glr_video_tutorial_model_2_faults_thumb.png
         :link: sphx_glr_tutorials_a_getting_started_video_tutorial_model_2_faults.py
         :link-type: ref

         Break the layers, and offset them.

      .. grid-item-card:: 3. Onlap
         :img-top: /tutorials/a_getting_started/images/thumb/sphx_glr_video_tutorial_model_3_onlap_thumb.png
         :link: sphx_glr_tutorials_a_getting_started_video_tutorial_model_3_onlap.py
         :link-type: ref

         Layers that end against older rock.

   .. container:: gp-video-link

      `More on the GemPy YouTube channel <https://www.youtube.com/@GemPy3D>`_

Prefer to read?

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: :octicon:`rocket;1.2em` First steps
      :link: sphx_glr_tutorials_first_steps
      :link-type: ref

      Short pages, from nothing to a model of your own data.

   .. grid-item-card:: :octicon:`book;1.2em` Fundamentals
      :link: sphx_glr_tutorials_b_fundamentals
      :link-type: ref

      Input data, sections, grids, 2D and 3D plots, saving.

   .. grid-item-card:: :octicon:`milestone;1.2em` Reading paths
      :link: start_here
      :link-type: ref

      Student, field geologist, mining, hydrogeology or developer.

Do a task
---------

How-to guides: one recipe per page, for data you already have.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :octicon:`upload;1.2em` Getting your data in
      :link: sphx_glr_how_to_data
      :link-type: ref

      GIS layers, field maps, compass readings, sections, well tops, drillholes.

   .. grid-item-card:: :octicon:`stack;1.2em` Geological structures
      :link: sphx_glr_how_to_structures
      :link-type: ref

      Folds, pinch-outs, intrusions, dykes, salt, unconformities, faults, thrusts.

   .. grid-item-card:: :octicon:`question;1.2em` Testing and asking questions
      :link: sphx_glr_how_to_questions
      :link-type: ref

      Checks against maps, boreholes and gravity; wells, tunnels, CO2 traps.

   .. grid-item-card:: :octicon:`file-media;1.2em` Maps, figures and hand-off
      :link: sphx_glr_how_to_outputs
      :link-type: ref

      Report figures, GeoTIFF maps, slices, volumes, files for simulators.

Go deeper
---------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: :octicon:`apps;1.2em` Meshing
      :link: sphx_glr_tutorials_d_meshing
      :link-type: ref

      Octrees, watertight meshes, tetrahedral volumes.

   .. grid-item-card:: :octicon:`globe;1.2em` Geological space
      :link: sphx_glr_tutorials_e_geological_space
      :link-type: ref

      Distances and anisotropy that follow the structure.

   .. grid-item-card:: :octicon:`graph;1.2em` Interpolating properties
      :link: sphx_glr_tutorials_f_interpolation
      :link-type: ref

      Kriging, simulation and facies inside a model.

   .. grid-item-card:: :octicon:`database;1.2em` Resource estimation
      :link: sphx_glr_tutorials_g_resource_estimation
      :link-type: ref

      From drillholes to a reported estimate.

   .. grid-item-card:: :octicon:`tools;1.2em` Advanced
      :link: sphx_glr_tutorials_c_advanced
      :link-type: ref

      Gravity, topology, PyTorch gradients, finite faults, MODFLOW.

   .. grid-item-card:: :octicon:`image;1.2em` Example models
      :link: examples/index
      :link-type: doc

      Simple geometries and models of real places.

.. toctree::
   :hidden:
   :maxdepth: 1

   Get started <start_here>
   Tutorials <tutorials/index>
   How-to guides <how_to/index>
   Examples <examples/index>
   Reference <guides/index>
   API <api_reference>


Features
--------

.. grid:: 1 1 2 2
   :gutter: 4

   .. grid-item::

      **Geological features**

      ``GemPy`` models complex 3D geological scenarios, including:

      * multiple conformal layers (e.g. sequences of sedimentary layers);
      * several sequences of layers, with conformal continuation or unconformities;
      * magmatic bodies of (almost) arbitrary shapes;
      * faults (offset calculated automatically from affected geological objects);
      * full fault networks (faults affecting faults);
      * folds (affecting single layers or entire layer stacks, including overturned
        and recumbent folds).

      Combining these elements allows realistic 3D geological models, on a par with
      most commercial geomodeling software.

   .. grid-item::

      **Interpolation approach**

      ``GemPy`` interpolates a 3D scalar field with a universal cokriging method
      devised by Lajaunie et al. (1997) and extended by Calcagno et al. (2008);
      geologically significant interfaces are isosurfaces of this field. It takes the
      two most relevant geological input data types directly:

      * **Surface contact points**: 3D coordinates of points marking the boundaries
        between features (layer interfaces, fault planes, unconformities).
      * **Orientation measurements**: poles perpendicular to the dip of surfaces at
        any point in 3D space.

      Topological elements, such as several stratigraphic sequences and complex fault
      networks, are part of the model too.

.. image:: ./_images/data_to_model.png
   :alt: From input data to a geological model

**Integrated visualization.** Models generated with ``GemPy`` can be shown as 2D
sections or geological maps with `matplotlib <https://matplotlib.org/stable/index.html>`_,
including hillshading, and in interactive 3D with `PyVista <https://www.pyvista.org>`_.

.. image:: _images/3D_view_pyvista_example.png
   :alt: A GemPy model in a PyVista 3D view
   :width: 70%

For the theory behind ``GemPy``, see the **open access scientific publication**
`"GemPy 1.0: open-source stochastic geological modeling and inversion" by de la Varga
et al. (2019) <https://www.geosci-model-dev.net/12/1/2019/gmd-12-1-2019.pdf>`_.

Publications using GemPy
------------------------

- Marquetto, L., Jüstel, A., Troian, G.C., Reginato, P.A.R & Simões, J.C. (2024). `Developing a 3D hydrostratigraphical model of the emerged part of the Pelotas Basin along the northern coast of Rio Grande do Sul state, Brazil <https://link.springer.com/article/10.1007/s12665-024-11609-y>`_. Environmental Earth Sciences, 83, 329.

- Brisson, S., Wellmann, F., Chudalla, N., von Harten, J., & von Hagke, C. (2023). `Estimating uncertainties in 3-D models of complex fold-and-thrust belts: A case study of the Eastern Alps triangle zone <https://www.sciencedirect.com/science/article/pii/S2590197423000046>`_. Applied Computing and Geosciences, 18, 100115.

- Liang, Z., de la Varga, M., & Wellmann, F. (2023). `Kernel method for gravity forward simulation in implicit probabilistic geologic modeling <https://pubs.geoscienceworld.org/geophysics/article/88/3/G43/621596/Kernel-method-for-gravity-forward-simulation-in?casa_token=VjCR7rYOkKoAAAAA:W81L1AXgW_j9GiYPciBvLIdL8Zo66IzYVYiU6Ri8xLgIjbzTmpcDE74rzmAwnokX_71_XKg>`_. Geophysics, 88(3), G43-G55.

- Kong, S., Oh, J., Yoon, D., Ryu, D. W., & Kwon, H. S. (2023). `Integrating Deep Learning and Deterministic Inversion for Enhancing Fault Detection in Electrical Resistivity Surveys <https://www.mdpi.com/2076-3417/13/10/6250>`_. Applied Sciences, 13(10), 6250.

- Thomas, A. T., Micallef, A., Duan, S., & Zou, Z. (2023). `Characteristics and controls of an offshore freshened groundwater system in the Shengsi region, East China Sea <https://www.frontiersin.org/articles/10.3389/feart.2023.1198215/full>`_. Frontiers in Earth Science, 11, 1198215.

- Haehnel, P., Freund, H., Greskowiak, J., & Massmann, G. (2023). `Development of a three-dimensional hydrogeological model for the island of Norderney (Germany) using GemPy <https://doi.org/10.1002/gdj3.208>`_. Geoscience Data Journal, 00, 1–17.

- Jüstel, A., de la Varga, M., Chudalla, N., Wagner, J. D., Back, S., & Wellmann, F. (2023). `From Maps to Models-Tutorials for structural geological modeling using GemPy and GemGIS <https://jose.theoj.org/papers/10.21105/jose.00185>`_. Journal of Open Source Education, 6(66), 185.

- Thomas, A. T., von Harten, J., Jusri, T., Reiche, S., & Wellmann, F. (2022). `An integrated modeling scheme for characterizing 3D hydrogeological heterogeneity of the New Jersey shelf <https://link.springer.com/article/10.1007/s11001-022-09475-z>`_. Marine Geophysical Research, 43, 11.

- Sehsah, H., Eldosouky, A. M., & Pham, L. T. (2022). `Incremental Emplacement of the Sierra Nevada Batholith Constrained by U-Pb Ages and Potential Field Data <https://www.journals.uchicago.edu/doi/full/10.1086/722724?casa_token=pkl8XXrtyokAAAAA:YeIh1t-qwt6AT8yz_vTj4OQapaR1_nZUjS3Az_77VZXlpyfGu0cN5DSzrz6NNjoj4Qv5iud4rdc>`_. The Journal of Geology, 130(5), 381-391.

- von Harten, J., de la Varga, M., Hillier, M., & Wellmann, F. (2021). `Informed Local Smoothing in 3D Implicit Geological Modeling <https://www.mdpi.com/2075-163X/11/11/1281>`_. Minerals 2021, 11, 1281.

- Schaaf, A., de la Varga, M., Wellmann, F., & Bond, C. E. (2021). `Constraining stochastic 3-D structural geological models with topology information using approximate Bayesian computation in GemPy 2.1 <https://gmd.copernicus.org/articles/14/3899/2021/gmd-14-3899-2021.html>`_. Geosci. Model Dev., 14(6), 3899-3913. doi:10.5194/gmd-14-3899-2021.

- Güdük, N., de la Varga, M., Kaukolinna, J., & Wellmann, F. (2021). `Model-Based Probabilistic Inversion Using Magnetic Data: A Case Study on the Kevitsa Deposit <https://www.mdpi.com/2076-3263/11/4/150>`_. Geosciences, 11(4):150.

- Wu, J., & Sun, B. (2021). `Discontinuous mechanical analysis of manifold element strain of rock slope based on open source Gempy <https://www.e3s-conferences.org/articles/e3sconf/abs/2021/24/e3sconf_caes2021_03084/e3sconf_caes2021_03084.html>`_. In E3S Web of Conferences (Vol. 248, p. 03084). EDP Sciences.

- Stamm, F. A., de la Varga, M., & Wellmann, F. (2019). `Actors, actions, and uncertainties: optimizing decision-making based on 3-D structural geological models <https://se.copernicus.org/articles/10/2015/2019/se-10-2015-2019.html>`_. Solid Earth, 10, 2015–2043.

- Wellmann, F., Schaaf, A., de la Varga, M., & von Hagke, C. (2019). `From Google Earth to 3D Geology Problem 2: Seeing Below the Surface of the Digital Earth <https://www.sciencedirect.com/science/article/pii/B9780128140482000156>`_. In Developments in Structural Geology and Tectonics (Vol. 5, pp. 189-204). Elsevier.


References
----------

* de la Varga, M., Schaaf, A., and Wellmann, F.: GemPy 1.0: *open-source stochastic geological modeling and inversion,* Geosci. Model Dev., 12, 1–32, https://doi.org/10.5194/gmd-12-1-2019, 2019.
* Calcagno, P., Chilès, J. P., Courrioux, G., & Guillen, A. (2008). *Geological modelling from field data and geological knowledge: Part I. Modelling method coupling 3D potential-field interpolation and geological rules.* Physics of the Earth and Planetary Interiors, 171(1-4), 147-157.
* Lajaunie, C., Courrioux, G., & Manuel, L. (1997). *Foliation fields and 3D cartography in geology: principles of a method based on potential interpolation.* Mathematical Geology, 29(4), 571-584.

Indices: :ref:`genindex` · :ref:`search`

.. grid:: 2
   :class-container: gp-partners

   .. grid-item::

      .. image:: _static/logos/logo_CGRE.png
         :alt: CGRE, RWTH Aachen University
         :width: 70%

   .. grid-item::

      .. image:: _static/logos/Terranigma.png
         :alt: Terranigma Solutions
         :width: 70%

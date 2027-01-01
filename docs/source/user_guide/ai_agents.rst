Coding with AI agents
=====================

Claude Code, Codex, Grok, Cursor, Copilot, Gemini CLI and similar tools can write tmmax scripts for you. Without help they may
invent function names, mix up nanometres and metres, or take the interface of version 1.0. tmmax brings a guide against this. It has the rules, tested recipes, a
table of all materials and a list of all functions, and it belongs to the version that you have installed.

What to do
----------

**Any agent.** Put these lines into the file with instructions of *your* project. Most tools read ``AGENTS.md``; for Claude Code write ``@AGENTS.md`` into
``CLAUDE.md``.

.. code-block:: md

   ## Thin films
   Use tmmax for the optics of thin films. Before you write code, run `tmmax guide` and follow it.
   Find functions with `tmmax guide api --find WORD`. Do not guess names.

In a chat without a shell, paste the output of ``tmmax guide`` or give the address https://tmmax.readthedocs.io/en/latest/llms-full.txt.

**Tools with Agent Skills** (Claude Code, Codex, Cursor and others). The guide is a skill in the `open format <https://agentskills.io>`_ inside the installed
package. Link it into your project, and the agent loads it by itself when a task is about thin films:

.. code-block:: bash

   uvx library-skills                  # finds the skills of all installed packages and links them into .agents/skills
   uvx library-skills --claude         # also into .claude/skills

Run this in the folder of your project that holds the virtual environment ``.venv`` with tmmax; on Windows add ``--copy``. With conda, or without ``uv``, copy
the folder ``tmmax/.agents/skills/tmmax`` of the package to ``.agents/skills/tmmax`` or ``.claude/skills/tmmax`` by hand.

Reading the guide
-----------------

.. code-block:: bash

   tmmax guide                         # the rules and the pattern for every task
   tmmax guide recipes                 # scripts for design, fits, solar cells, colour, tolerances ...
   tmmax guide materials               # names, own data, dispersion formulas
   tmmax guide material_table --find SiO2
   tmmax guide api --find cone         # search in the list of all functions

Ask well, check the answer
--------------------------

Name what the program cannot know: the materials and where their data come from, the substrate and its thickness, the polarization, the angles, the range of
wavelengths. For example:

   Design a broadband anti-reflection coating for 420 to 680 nm on N-BK7, at most 6 layers of TiO2 and SiO2, each thicker than 10 nm. Unpolarized light up to
   30 degrees. Use tmmax. Show R before and after, the thicknesses, and what 1 % thickness error does to R.

The result is yours, so look at these points before you use it:

- Does the script call ``tmmax.validate.check_inputs``? It finds wrong units and wavelengths without data.
- Are R and T between 0 and 1, and is ``R + T`` equal to 1 for lossless materials?
- Is the data set of every material named, and does it fit your process? :doc:`materials` explains how films differ from crystals.
- Is the back side of the substrate included if your sample has one?
- Does a case with a known answer come out right, such as the bare substrate?

For changes to tmmax itself
---------------------------

``AGENTS.md`` in the `repository <https://github.com/bahremsd/tmmax>`_ holds the rules for agents that work on the library: checks, layers, conventions, tests.

Files
-----

==============================================  =====================================================================
File                                            For
==============================================  =====================================================================
``tmmax/.agents/skills/tmmax/SKILL.md``         agents and people who use tmmax; printed by ``tmmax guide``
``tmmax/.agents/skills/tmmax/references/``      recipes, materials, list of all functions
``AGENTS.md``, ``CLAUDE.md``                    agents that change tmmax
``llms.txt``, ``llms-full.txt``                 chat programs and search tools that read the documentation on the web
==============================================  =====================================================================

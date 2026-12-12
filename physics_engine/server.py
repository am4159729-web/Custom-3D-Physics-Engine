<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>3D Physics Engine Sandbox</title>
  <link rel="stylesheet" href="style.css" />
  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
      }
    }
  </script>
</head>
<body>
  <div id="app">
    <main id="viewport">
      <div id="hud">
        <div><span>FPS</span><strong id="stat-fps">60</strong></div>
        <div><span>Time</span><strong id="stat-time">0.00s</strong></div>
        <div><span>Bodies</span><strong id="stat-bodies">0</strong></div>
        <div><span>Contacts</span><strong id="stat-contacts">0</strong></div>
      </div>
      <div id="hint">Left-drag: Orbit &bull; Right-drag: Pan &bull; Scroll: Zoom</div>
    </main>

    <aside id="sidebar">
      <h1>Physics Sandbox</h1>

      <section class="panel">
        <h2>Simulation</h2>
        <div class="btn-row">
          <button id="btn-toggle" class="primary">Pause</button>
          <button id="btn-step">Step</button>
          <button id="btn-clear" class="danger">Clear</button>
        </div>
        <div class="btn-grid-2">
          <button data-preset="default">Default</button>
          <button data-preset="tower">Tower</button>
          <button data-preset="rain">Rain</button>
          <button data-preset="compound">Custom Demo</button>
        </div>
      </section>

      <section class="panel">
        <h2>Gravity (Y: <span id="gravity-val">-9.81</span> m/s&sup2;)</h2>
        <input id="gravity-slider" type="range" min="-20" max="5" step="0.01" value="-9.81" />
        <div class="btn-row">
          <button data-gravity="-9.81">Earth</button>
          <button data-gravity="-1.62">Moon</button>
          <button data-gravity="0">Zero-G</button>
        </div>
      </section>

      <section class="panel">
        <h2>Spawn Object</h2>

        <div class="tabs">
          <button type="button" id="tab-basic" class="tab active">Basic Shape</button>
          <button type="button" id="tab-builder" class="tab">Custom Builder</button>
        </div>

        <form id="spawn-form">
          <div id="basic-section">
            <label>
              Shape
              <select id="shape-select">
                <option value="sphere">Sphere</option>
                <option value="box">Box</option>
                <option value="cylinder">Cylinder</option>
              </select>
            </label>

            <div id="sphere-fields">
              <label>
                Radius
                <input id="radius" type="number" min="0.1" max="5" step="0.05" value="0.6" />
              </label>
            </div>

            <div id="box-fields" class="hidden">
              <div class="grid-3">
                <label>W <input id="width" type="number" min="0.1" max="8" step="0.1" value="1.2" /></label>
                <label>H <input id="height" type="number" min="0.1" max="8" step="0.1" value="1.2" /></label>
                <label>D <input id="depth" type="number" min="0.1" max="8" step="0.1" value="1.2" /></label>
              </div>
            </div>

            <div id="cylinder-fields" class="hidden">
              <div class="grid-2">
                <label>Radius <input id="cyl-radius" type="number" min="0.1" max="5" step="0.05" value="0.5" /></label>
                <label>Height <input id="cyl-height" type="number" min="0.1" max="8" step="0.1" value="1.4" /></label>
              </div>
            </div>

            <label>
              Color
              <input id="color" type="color" value="#38bdf8" />
            </label>
          </div>

          <div id="builder-section" class="hidden">
            <div class="field-group">
              <span class="group-label">Templates</span>
              <div class="btn-row">
                <button type="button" data-template="hammer">Hammer</button>
                <button type="button" data-template="barbell">Barbell</button>
                <button type="button" data-template="table">Table</button>
              </div>
            </div>

            <div class="sub-card">
              <div class="grid-2">
                <label>
                  Part Type
                  <select id="part-shape">
                    <option value="box">Cube / Box</option>
                    <option value="sphere">Sphere</option>
                    <option value="cylinder">Cylinder</option>
                  </select>
                </label>
                <label>
                  Part Color
                  <input id="part-color" type="color" value="#f59e0b" />
                </label>
              </div>

              <div id="part-box-fields" class="grid-3">
                <label>W <input id="part-w" type="number" min="0.08" max="6" step="0.1" value="1.0" /></label>
                <label>H <input id="part-h" type="number" min="0.08" max="6" step="0.1" value="0.5" /></label>
                <label>D <input id="part-d" type="number" min="0.08" max="6" step="0.1" value="0.5" /></label>
              </div>

              <div id="part-sphere-fields" class="hidden">
                <label>
                  Radius
                  <input id="part-r" type="number" min="0.08" max="4" step="0.05" value="0.45" />
                </label>
              </div>

              <div id="part-cyl-fields" class="grid-2 hidden">
                <label>Radius <input id="part-cr" type="number" min="0.08" max="4" step="0.05" value="0.2" /></label>
                <label>Height <input id="part-ch" type="number" min="0.08" max="6" step="0.1" value="1.5" /></label>
              </div>

              <div class="field-group">
                <span class="group-label">Local Offset (X, Y, Z)</span>
                <div class="grid-3">
                  <input id="part-x" type="number" step="0.1" value="0" />
                  <input id="part-y" type="number" step="0.1" value="0" />
                  <input id="part-z" type="number" step="0.1" value="0" />
                </div>
              </div>

              <div class="field-group">
                <span class="group-label">Local Rotation deg (X, Y, Z)</span>
                <div class="grid-3">
                  <input id="part-rx" type="number" step="15" value="0" />
                  <input id="part-ry" type="number" step="15" value="0" />
                  <input id="part-rz" type="number" step="15" value="0" />
                </div>
              </div>

              <label>
                Part Weight (mass share)
                <input id="part-mass" type="number" min="0.1" max="50" step="0.2" value="1.0" />
              </label>

              <div class="btn-row">
                <button type="button" id="btn-add-part" class="secondary">+ Add Part</button>
                <button type="button" id="btn-clear-parts" class="danger">Clear</button>
              </div>
            </div>

            <div class="field-group">
              <span class="group-label">Parts (<span id="parts-count">0</span>)</span>
              <div id="parts-list" class="parts-list"></div>
            </div>
          </div>

          <hr class="divider" />

          <label>
            Total Mass (0 = static)
            <input id="mass" type="number" min="0" max="100" step="0.5" value="2.0" />
          </label>

          <label>
            Bounciness (Restitution): <span id="restitution-val">0.45</span>
            <input id="restitution" type="range" min="0" max="1" step="0.05" value="0.45" />
          </label>

          <label>
            Friction: <span id="friction-val">0.55</span>
            <input id="friction" type="range" min="0" max="1.5" step="0.05" value="0.55" />
          </label>

          <div class="field-group">
            <span class="group-label">Spawn Position (X, Y, Z)</span>
            <div class="grid-3">
              <input id="pos-x" type="number" step="0.2" value="0" />
              <input id="pos-y" type="number" step="0.2" value="5" />
              <input id="pos-z" type="number" step="0.2" value="0" />
            </div>
          </div>

          <div class="field-group">
            <span class="group-label">Initial Velocity (X, Y, Z)</span>
            <div class="grid-3">
              <input id="vel-x" type="number" step="0.5" value="0" />
              <input id="vel-y" type="number" step="0.5" value="0" />
              <input id="vel-z" type="number" step="0.5" value="0" />
            </div>
          </div>

          <button type="submit" id="btn-spawn" class="primary full">Spawn Object</button>
        </form>
      </section>
    </aside>
  </div>

  <script type="module" src="app.js"></script>
</body>
</html>

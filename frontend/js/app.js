let wsClient = null;

// ============================================================================
// 1. Interactive Neuromorphic Brain Allocation & Raycasting Engine
// ============================================================================
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });

renderer.setSize(window.innerWidth, window.innerHeight);
document.getElementById('brain-container').appendChild(renderer.domElement);

const TOTAL_LAYERS = 64;
const brainGroup = new THREE.Group();
const nodeGeometry = new THREE.BufferGeometry();
const positions = [];
const nodeColors = [];
const layerMeta = [];

// Split the 64 structural model layers into clear human brain function zones
const FUNCTION_ZONES = {
    MATH:     { range: [0, 16],   color: [1.0, 0.1, 0.1], desc: "Cerebellum - Handles algorithmic calculus rows" },
    LANGUAGE: { range: [16, 36],  color: [0.1, 1.0, 0.1], desc: "Frontal Lobe - Manages semantic dictionary layers" },
    CODING:   { range: [36, 54],  color: [0.1, 0.1, 1.0], desc: "Parietal Lobe - Controls C++/Python matrix syntax" },
    SPECIAL:  { range: [54, 64],  color: [0.8, 0.0, 0.8], desc: "Occipital Lobe - Hyper-specific niche knowledge cells" }
};

function buildInteractiveBrain() {
    for (let i = 0; i < TOTAL_LAYERS; i++) {
        let pct = i / TOTAL_LAYERS;
        let theta = pct * Math.PI;
        let phi = pct * Math.PI * 2.0;

        let x = 2.8 * Math.sin(theta) * Math.cos(phi) * (1.0 + 0.15 * Math.sin(phi * 6.0));
        let y = 2.2 * Math.cos(theta) * (1.0 + 0.12 * Math.cos(theta * 8.0));
        let z = 3.6 * Math.sin(theta) * Math.sin(phi) + (pct * 1.2) - 0.6;

        positions.push(x, y, z);

        let r = 0.0, g = 1.0, b = 1.0;
        let zoneLabel = "UNKNOWN";
        let zoneDesc = "General Parameter";

        for (const [zone, meta] of Object.entries(FUNCTION_ZONES)) {
            if (i >= meta.range[0] && i < meta.range[1]) {
                [r, g, b] = meta.color;
                zoneLabel = zone;
                zoneDesc = meta.desc;
                break;
            }
        }
        nodeColors.push(r, g, b);

        layerMeta.push({
            layer_id: i,
            tensor_key: `blk.${i}.attn_q.weight`,
            color_idx: i * 3,
            default_color: [r, g, b],
                function_zone: zoneLabel,
                description: zoneDesc
        });
    }

    nodeGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    nodeGeometry.setAttribute('color', new THREE.Float32BufferAttribute(nodeColors, 3));
}

buildInteractiveBrain();

const nodeMaterial = new THREE.PointsMaterial({
    size: 0.28, vertexColors: true, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending
});
const brainPoints = new THREE.Points(nodeGeometry, nodeMaterial);
brainGroup.add(brainPoints);

// Synapse wire connection mesh lines
const lineMaterial = new THREE.LineBasicMaterial({
    color: 0x002266, transparent: true, opacity: 0.15, blending: THREE.AdditiveBlending
});
const lineGeometry = new THREE.BufferGeometry();
const linePositions = [];
for(let i=0; i<positions.length-3; i+=3) {
    linePositions.push(positions[i], positions[i+1], positions[i+2], positions[i+3], positions[i+4], positions[i+5]);
}
lineGeometry.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
const brainSynapses = new THREE.LineSegments(lineGeometry, lineMaterial);
brainGroup.add(brainSynapses);

scene.add(brainGroup);
camera.position.set(0, 1.5, 7);

// Raycasting click mechanics tracking layer
const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 0.25; // Click radius margin
const mouse = new THREE.Vector2();

window.addEventListener('click', (event) => {
    // Standardize mouse screen coordinate projections
    mouse.x = (event.clientX / window.innerWidth) * 2 - 1;
    mouse.y = -(event.clientY / window.innerHeight) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObject(brainPoints);

    if (intersects.length > 0) {
        const clickedNodeIndex = intersects[0].index;
        const meta = layerMeta[clickedNodeIndex];

        // Populate the drill-down inspector pane instantly
        document.getElementById('drilldown-pane').style.display = 'block';
        document.getElementById('inspect-layer-id').innerText = meta.layer_id;
        document.getElementById('inspect-tensor').innerText = meta.tensor_key;
        document.getElementById('inspect-zone').innerText = meta.function_zone;
        document.getElementById('inspect-desc').innerText = meta.description;

        // Flash node selection matrix to bright white
        const colorArray = nodeGeometry.attributes.color.array;
        const cIdx = meta.color_idx;
        colorArray[cIdx] = 1.0; colorArray[cIdx+1] = 1.0; colorArray[cIdx+2] = 1.0;
        nodeGeometry.attributes.color.needsUpdate = true;

        setTimeout(() => {
            [colorArray[cIdx], colorArray[cIdx+1], colorArray[cIdx+2]] = meta.default_color;
            nodeGeometry.attributes.color.needsUpdate = true;
        }, 300);
    }
});

function animateVisualizer() {
    requestAnimationFrame(animateVisualizer);
    brainGroup.rotation.y += 0.002;
    renderer.render(scene, camera);
}
animateVisualizer();

// ============================================================================
// 2. Sliders & Dynamic Packaging Pipeline Broker
// ============================================================================
window.updateAllocation = function() {
    const mathVal = parseInt(document.getElementById('slider-math').value);
    const langVal = parseInt(document.getElementById('slider-lang').value);
    const codeVal = parseInt(document.getElementById('slider-code').value);
    const specVal = parseInt(document.getElementById('slider-spec').value);

    const total = mathVal + langVal + codeVal + specVal;
    const counter = document.getElementById('capacity-counter');
    counter.innerText = `${total}% / 100%`;

    const compileBtn = document.getElementById('compile-model-btn');
    if (total === 100) {
        counter.style.color = '#00ff66';
        compileBtn.disabled = false;
        compileBtn.style.opacity = "1.0";
    } else {
        counter.style.color = '#ff3333';
        compileBtn.disabled = true;
        compileBtn.style.opacity = "0.4";
    }
};

async function compileSovereignBrain() {
    const payload = {
        math: document.getElementById('slider-math').value,
        language: document.getElementById('slider-lang').value,
        coding: document.getElementById('slider-code').value,
        special: document.getElementById('slider-spec').value,
        special_topic: document.getElementById('special-text').value
    };

    const outputBox = document.getElementById('chat-output');
    outputBox.innerHTML += `\n\n[*] Initiating custom dataset generation and metadata baking...\n`;

    const res = await fetch("/api/model/customize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    }).then(r => r.json());

    outputBox.innerHTML += `[+] Dataset: ${res.dataset_status}\n[+] Compilation: ${res.compilation_status}\n`;
    outputBox.scrollTop = outputBox.scrollHeight;
}

function navigate(viewName) {
    document.querySelectorAll('.app-view').forEach(view => view.style.display = 'none');
    document.getElementById(`view-${viewName}`).style.display = 'flex';
}

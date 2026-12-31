import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Box3, Color, Mesh, MeshStandardMaterial, Vector3 } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { Download, Eye, EyeOff, Grid, RotateCcw } from 'lucide-react';

interface BoneModelMeshProps {
  modelUrl: string;
  showHighlight: boolean;
  wireframe: boolean;
  onLoaded?: () => void;
  onError?: (msg: string) => void;
}

const DEFAULT_CAMERA_POS: [number, number, number] = [0, 0, 1.35];

function BoneModelMesh({
  modelUrl,
  showHighlight,
  wireframe,
  onLoaded,
  onError,
}: BoneModelMeshProps) {
  const [sceneRoot, setSceneRoot] = useState<Mesh[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    const loader = new GLTFLoader();

    loader.load(
      modelUrl,
      (gltf) => {
        if (cancelled) return;
        const meshes: Mesh[] = [];
        const box = new Box3().setFromObject(gltf.scene);
        const center = new Vector3();
        box.getCenter(center);

        gltf.scene.traverse((obj) => {
          if (obj instanceof Mesh) {
            obj.geometry.computeVertexNormals();
            // Center geometry at the origin so orbit rotation feels natural
            obj.geometry.translate(-center.x, -center.y, -center.z);
            meshes.push(obj);
          }
        });

        setSceneRoot(meshes);
        onLoaded?.();
      },
      undefined,
      (err) => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : 'Failed to load 3D GLB model.';
        onError?.(message);
      },
    );

    return () => {
      cancelled = true;
    };
  }, [modelUrl, onLoaded, onError]);

  // Build materials cleanly so toggling highlight switches vertex colors instantly
  const materials = useMemo(() => {
    return (sceneRoot ?? []).map((mesh) => {
      const hasVertexColors = Boolean(mesh.geometry.getAttribute('color'));
      const useVertexColors = hasVertexColors && showHighlight;
      return new MeshStandardMaterial({
        color: useVertexColors ? new Color('#f6f1e6') : new Color('#e6decb'),
        vertexColors: useVertexColors,
        roughness: 0.42,
        metalness: 0.04,
        wireframe,
      });
    });
  }, [sceneRoot, showHighlight, wireframe]);

  useEffect(() => {
    return () => {
      materials.forEach((mat) => mat.dispose());
    };
  }, [materials]);

  if (!sceneRoot || sceneRoot.length === 0) return null;

  return (
    <group>
      {sceneRoot.map((mesh, idx) => {
        const isTumorMesh = mesh.name.toLowerCase().includes('tumor');
        if (isTumorMesh && !showHighlight) return null;
        return (
          <mesh
            key={`${mesh.uuid}-${idx}`}
            geometry={mesh.geometry}
            material={materials[idx]}
            castShadow
            receiveShadow
          />
        );
      })}
    </group>
  );
}

interface CameraControllerProps {
  resetSignal: number;
}

function CameraController({ resetSignal }: CameraControllerProps) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera } = useThree();

  useEffect(() => {
    if (resetSignal === 0) return;
    camera.position.set(...DEFAULT_CAMERA_POS);
    camera.lookAt(0, 0, 0);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [resetSignal, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={0.35}
      maxDistance={4.0}
    />
  );
}

interface BoneViewer3DProps {
  modelUrl: string | null;
  objUrl?: string | null;
  showHighlight: boolean;
  hasHighlightData: boolean;
  simulatedDeformation?: boolean;
  onToggleHighlight: () => void;
  meshStats?: {
    vertex_count: number;
    face_count: number;
  } | null;
}

export function BoneViewer3D({
  modelUrl,
  objUrl,
  showHighlight,
  hasHighlightData,
  simulatedDeformation = false,
  onToggleHighlight,
  meshStats,
}: BoneViewer3DProps) {
  const [resetSignal, setResetSignal] = useState(0);
  const [wireframe, setWireframe] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    if (modelUrl) {
      setIsLoading(true);
      setLoadError(null);
    }
  }, [modelUrl]);

  return (
    <div className="relative flex h-full min-h-[460px] flex-col overflow-hidden rounded-xl border border-slate-700/80 bg-slate-950">
      {/* Top toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Interactive 2.5D Bone View
          </h3>
          {/* <p className="text-[11px] text-amber-300/90">
            Approximate 2.5D visualization — not exact patient-specific 3D anatomy
          </p> */}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleHighlight}
            disabled={!modelUrl || !hasHighlightData}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              showHighlight && hasHighlightData
                ? 'border-rose-500/60 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30'
                : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
            } disabled:cursor-not-allowed disabled:opacity-40`}
            title={
              hasHighlightData
                ? 'Toggle manually confirmed abnormality highlight'
                : 'Draw a region on the Original X-ray to enable highlighting'
            }
          >
            {showHighlight && hasHighlightData ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Highlight
          </button>

          <button
            type="button"
            onClick={() => setWireframe((w) => !w)}
            disabled={!modelUrl}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              wireframe
                ? 'border-sky-500/60 bg-sky-500/20 text-sky-200'
                : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
            } disabled:cursor-not-allowed disabled:opacity-40`}
          >
            <Grid className="h-3.5 w-3.5" />
            Mesh
          </button>

          <button
            type="button"
            onClick={() => setResetSignal((n) => n + 1)}
            disabled={!modelUrl}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Camera
          </button>
        </div>
      </div>

      {/* 3D Canvas area */}
      <div className="relative flex-1 bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950">
        {!modelUrl ? (
          <div className="flex h-full min-h-[380px] flex-col items-center justify-center p-8 text-center">
            <div className="mb-3 rounded-full border border-slate-700 bg-slate-900 p-4 text-slate-500">
              <RotateCcw className="h-6 w-6" />
            </div>
            <p className="text-sm font-medium text-slate-300">No 2.5D Bone Model Generated Yet</p>
            <p className="mt-1 max-w-sm text-xs text-slate-500">
              Upload a hand X-ray and click <span className="text-sky-400">Analyze X-ray</span> to
              generate an interactive bone surface directly from the segmented radiograph.
            </p>
          </div>
        ) : (
          <Canvas
            camera={{ position: DEFAULT_CAMERA_POS, fov: 40, near: 0.01, far: 100 }}
            shadows
          >
            <color attach="background" args={['#090d16']} />
            {/* Soft 3-point studio lighting for smooth rounded bone definition */}
            <ambientLight intensity={0.48} color="#f5f0e6" />
            <directionalLight position={[2.2, 3.0, 3.8]} intensity={1.35} color="#fff7eb" castShadow />
            <directionalLight position={[-2.8, 0.8, 2.2]} intensity={0.55} color="#cfe0f5" />
            <directionalLight position={[0.0, -1.8, -3.5]} intensity={0.75} color="#e2e8f0" />
            <BoneModelMesh
              modelUrl={modelUrl}
              showHighlight={showHighlight}
              wireframe={wireframe}
              onLoaded={() => setIsLoading(false)}
              onError={(msg) => {
                setIsLoading(false);
                setLoadError(msg);
              }}
            />
            <CameraController resetSignal={resetSignal} />
          </Canvas>
        )}

        {isLoading && modelUrl && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/60">
            <span className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200">
              Loading 2.5D bone mesh...
            </span>
          </div>
        )}

        {loadError && (
          <div className="absolute inset-x-4 bottom-4 rounded-lg border border-rose-500/40 bg-rose-950/80 px-3 py-2 text-xs text-rose-200">
            {loadError}
          </div>
        )}

        {simulatedDeformation && hasHighlightData && (
          <div className="pointer-events-none absolute left-3 top-3 rounded-md border border-amber-500/50 bg-amber-950/85 px-2.5 py-1 text-[11px] font-medium text-amber-200">
            Simulated local deformation active (demo only)
          </div>
        )}
      </div>

      {/* Footer stats & download links */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/90 px-4 py-2 text-[11px] text-slate-400">
        <div className="flex items-center gap-3">
          <span>Drag to rotate • Scroll to zoom</span>
          {meshStats && (
            <span className="text-slate-500">
              {meshStats.vertex_count.toLocaleString()} verts •{' '}
              {meshStats.face_count.toLocaleString()} faces
            </span>
          )}
        </div>

        {(modelUrl || objUrl) && (
          <div className="flex items-center gap-2">
            {modelUrl && (
              <a
                href={modelUrl}
                download="bone_model.glb"
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200 hover:bg-slate-700"
              >
                <Download className="h-3 w-3" /> GLB
              </a>
            )}
            {objUrl && (
              <a
                href={objUrl}
                download="bone_model.obj"
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200 hover:bg-slate-700"
              >
                <Download className="h-3 w-3" /> OBJ
              </a>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

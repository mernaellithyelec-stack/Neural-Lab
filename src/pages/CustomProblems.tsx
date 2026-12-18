import { useEffect, useMemo, useState } from 'react';
import { NeuralNetwork, ACTIVATIONS, ACTIVATION_NAMES, builder, type ActivationName, type NetworkSpec, type TrainingSample } from '../engine';
import { Button, NumberField, Panel, Select } from '../components/ui/primitives';
import { useLab } from '../store/labStore';

type Mode = 'train' | 'forward';
const activationOptions = ACTIVATION_NAMES.map((name) => ({ value: name, label: ACTIVATIONS[name].label }));
const resizeVector = (values: number[], size: number): number[] => Array.from({ length: size }, (_, index) => values[index] ?? 0);
const sizesFrom = (spec: NetworkSpec): number[] => spec.layers.map((layer) => spec.neurons.filter((neuron) => neuron.layerId === layer.id).length);
const sizeText = (spec: NetworkSpec): string => sizesFrom(spec).join(',');
const layerActivation = (spec: NetworkSpec, kind: 'hidden' | 'output'): ActivationName => {
  const layer = spec.layers.find((item) => item.kind === kind);
  return spec.neurons.find((neuron) => neuron.layerId === layer?.id)?.activation ?? 'sigmoid';
};

const defaultSamples = (spec: NetworkSpec): TrainingSample[] => {
  const inputs = sizesFrom(spec)[0] ?? 1;
  const outputs = sizesFrom(spec).at(-1) ?? 1;
  return [{ inputs: resizeVector(inputs === 2 ? [0.2, -1] : [], inputs), target: resizeVector([1], outputs) }];
};

const parseSizes = (raw: string): number[] | null => {
  const parts = raw.split(',').map((part) => Number(part.trim()));
  if (parts.length < 2 || parts.some((part) => !Number.isInteger(part) || part < 1 || part > 12)) return null;
  return parts.reduce((sum, value) => sum + value, 0) <= 64 ? parts : null;
};

function NumberInput({ value, onChange, label }: { value: number; onChange: (value: number) => void; label?: string }) {
  return (
    <label className="block min-w-0">
      {label ? <span className="mb-1 block font-mono text-[10px] text-lab-muted">{label}</span> : null}
      <input aria-label={label} type="number" step="0.1" value={Number.isFinite(value) ? value : 0}
        onChange={(event) => onChange(Number(event.target.value) || 0)}
        className="w-full min-w-[74px] font-mono text-[12px] tabular-nums" />
    </label>
  );
}

export default function CustomProblemsPage() {
  const liveSpec = useLab((state) => state.spec);
  const savedProblems = useLab((state) => state.savedProblems);
  const activeSavedProblemId = useLab((state) => state.activeSavedProblemId);
  const saveProblem = useLab((state) => state.saveProblem);
  const loadSavedProblem = useLab((state) => state.loadSavedProblem);
  const deleteSavedProblem = useLab((state) => state.deleteSavedProblem);
  const setPage = useLab((state) => state.setPage);
  const patchConfig = useLab((state) => state.patchConfig);

  const [spec, setSpec] = useState<NetworkSpec>(liveSpec);
  const [problemName, setProblemName] = useState(liveSpec.name);
  const [selectedProblemId, setSelectedProblemId] = useState(activeSavedProblemId ?? '');
  const [sizesText, setSizesText] = useState(sizeText(liveSpec));
  const [hiddenActivation, setHiddenActivation] = useState<ActivationName>(layerActivation(liveSpec, 'hidden'));
  const [outputActivation, setOutputActivation] = useState<ActivationName>(layerActivation(liveSpec, 'output'));
  const [samples, setSamples] = useState<TrainingSample[]>(defaultSamples(liveSpec));
  const [mode, setMode] = useState<Mode>('train');
  const [predictionInputs, setPredictionInputs] = useState<number[]>(defaultSamples(liveSpec)[0].inputs);
  const [learningRate, setLearningRate] = useState(0.05);
  const [epochs, setEpochs] = useState(1000);
  const [threshold, setThreshold] = useState(0.5);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [forwardOutputs, setForwardOutputs] = useState<number[] | null>(null);

  const engine = useMemo(() => new NeuralNetwork(spec), [spec]);
  const inputIds = engine.inputNeuronIds;
  const outputIds = engine.outputNeuronIds;
  const computedNeurons = spec.neurons.filter((neuron) => spec.layers.find((layer) => layer.id === neuron.layerId)?.kind !== 'input');
  const hiddenNeurons = spec.neurons.filter((neuron) => spec.layers.find((layer) => layer.id === neuron.layerId)?.kind === 'hidden');
  const trainRowsValid = samples.length > 0 && samples.every(
    (sample) => sample.inputs.length === inputIds.length && sample.target.length === outputIds.length &&
      [...sample.inputs, ...sample.target].every(Number.isFinite),
  );

  useEffect(() => {
    const profile = savedProblems.find((problem) => problem.id === activeSavedProblemId);
    if (!profile) return;
    setSpec(profile.spec);
    setProblemName(profile.name);
    setSelectedProblemId(profile.id);
    setSizesText(sizeText(profile.spec));
    setHiddenActivation(layerActivation(profile.spec, 'hidden'));
    setOutputActivation(layerActivation(profile.spec, 'output'));
    setSamples(profile.samples.map((sample) => ({ label: sample.label, inputs: [...sample.inputs], target: [...sample.target] })));
    setPredictionInputs([...profile.previewInputs]);
    setForwardOutputs(null);
    setError('');
  }, [activeSavedProblemId, savedProblems]);

  const loadDraft = (id: string): void => {
    setSelectedProblemId(id);
    setError('');
    setNotice('');
    if (id) {
      loadSavedProblem(id);
      return;
    }
    setSpec(liveSpec);
    setProblemName(liveSpec.name);
    setSizesText(sizeText(liveSpec));
    setHiddenActivation(layerActivation(liveSpec, 'hidden'));
    setOutputActivation(layerActivation(liveSpec, 'output'));
    setSamples(defaultSamples(liveSpec));
    setPredictionInputs(defaultSamples(liveSpec)[0].inputs);
    setForwardOutputs(null);
  };

  const build = (): void => {
    const sizes = parseSizes(sizesText);
    if (!sizes) {
      setError('Enter 2 or more comma-separated layer sizes. Each layer can have 1–12 neurons, with 64 neurons maximum total.');
      return;
    }
    let next = builder.buildLayeredSpec(problemName || `Custom Network (${sizes.join('-')})`, sizes, hiddenActivation);
    const output = next.layers[next.layers.length - 1];
    if (output) next = builder.setLayerActivation(next, output.id, outputActivation);
    setSpec(next);
    setSamples((current) => current.map((sample) => ({
      ...sample,
      inputs: resizeVector(sample.inputs, sizes[0]),
      target: resizeVector(sample.target, sizes[sizes.length - 1]),
    })));
    setPredictionInputs((current) => resizeVector(current, sizes[0]));
    setForwardOutputs(null);
    setError('');
    setNotice('Architecture is ready. Save the problem to use this exact network in Training Lab and 3D Simulator.');
  };

  const updateSample = (rowIndex: number, key: 'inputs' | 'target', valueIndex: number, value: number): void => {
    setSamples((current) => current.map((sample, index) => {
      if (index !== rowIndex) return sample;
      const vector = [...sample[key]];
      vector[valueIndex] = value;
      return { ...sample, [key]: vector };
    }));
    setNotice('');
  };

  const saveCurrent = (destination?: 'training' | 'simulator'): void => {
    if (destination === 'training' && !trainRowsValid) {
      setError(`Every example needs ${inputIds.length} input value(s) and ${outputIds.length} target value(s).`);
      return;
    }
    try {
      const name = problemName.trim() || 'Custom Problem';
      const id = saveProblem({
        id: selectedProblemId || undefined,
        name,
        spec: { ...spec, name },
        samples,
        previewInputs: predictionInputs,
      });
      setSelectedProblemId(id);
      patchConfig({ learningRate, epochs, threshold, loss: 'mse', updateMode: 'online' });
      setError('');
      setNotice(`Saved "${name}" with its network, weights, activations, inputs and examples.`);
      if (destination) setPage(destination);
    } catch (cause) {
      setError((cause as Error).message);
    }
  };

  const calculateOutputs = (): void => {
    if (predictionInputs.length !== inputIds.length || predictionInputs.some((value) => !Number.isFinite(value))) {
      setError(`Enter exactly ${inputIds.length} finite input value(s).`);
      return;
    }
    setForwardOutputs(engine.predict(predictionInputs));
    setError('');
  };

  const saveAndOpenTraining = (): void => saveCurrent('training');
  const saveAndOpenSimulator = (): void => saveCurrent('simulator');

  return (
    <div className="h-full overflow-y-auto p-4 xl:p-5">
      <div className="mx-auto max-w-[1500px] space-y-4">
        <div className="panel flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="min-w-0 flex-1">
            <p className="label-xs">Custom problem workbench</p>
            <h2 className="mt-1 text-page text-lab-text">Bring your own examples</h2>
            <p className="mt-1 text-[11.5px] text-lab-muted">Save one named problem and use the same network and data in Training Lab and 3D Simulator.</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <Button variant={mode === 'train' ? 'primary' : 'outline'} onClick={() => setMode('train')}>Training examples</Button>
            <Button variant={mode === 'forward' ? 'primary' : 'outline'} onClick={() => setMode('forward')}>Weights and output</Button>
          </div>
        </div>

        {error ? <div role="alert" className="rounded-card border border-lab-danger/40 bg-lab-danger/10 px-3 py-2 text-[12px] text-lab-text">{error}</div> : null}
        {notice ? <div role="status" className="rounded-card border border-lab-sage/35 bg-lab-sage/8 px-3 py-2 text-[12px] text-lab-text">{notice}</div> : null}

        <Panel title="Saved problem" subtitle="Select a saved problem or start a draft from the current Network Builder structure." actions={
          <div className="flex flex-wrap gap-1.5">
            <Button size="sm" variant="primary" onClick={() => saveCurrent()}>Save problem</Button>
            <Button size="sm" variant="outline" onClick={saveAndOpenTraining}>Save & open Training Lab</Button>
            <Button size="sm" variant="outline" onClick={saveAndOpenSimulator}>Save & open 3D Simulator</Button>
          </div>
        }>
          <div className="grid gap-3 md:grid-cols-[1fr_1fr_auto] md:items-end">
            <Select label="Saved problems" value={selectedProblemId} onChange={loadDraft} options={[
              { value: '', label: 'New draft from current network' },
              ...savedProblems.map((problem) => ({ value: problem.id, label: problem.name })),
            ]} />
            <label className="block"><span className="label-xs">Problem name</span><input className="mt-1.5 w-full" value={problemName} onChange={(event) => { setProblemName(event.target.value); setNotice(''); }} /></label>
            {selectedProblemId ? <Button variant="danger" onClick={() => { deleteSavedProblem(selectedProblemId); setSelectedProblemId(''); setNotice('Saved problem deleted.'); }}>Delete saved problem</Button> : null}
          </div>
        </Panel>

        <div className="grid gap-3 xl:grid-cols-[0.9fr_1.1fr]">
          <Panel title="1 · Network and activations" subtitle={`${engine.layerCount} layers · ${engine.neuronCount} neurons · ${engine.connectionCount} connections`}>
            <div className="space-y-3">
              <label className="block"><span className="label-xs">Layer sizes</span>
                <input className="mt-1.5 w-full font-mono" value={sizesText} onChange={(event) => setSizesText(event.target.value)} aria-label="Layer sizes" />
                <span className="field-help">Example: 2,2,1 means 2 inputs, 2 hidden neurons, 1 output.</span>
              </label>
              <div className="grid gap-2 sm:grid-cols-2">
                <Select label="Hidden activation" value={hiddenActivation} options={activationOptions} onChange={(value) => setHiddenActivation(value as ActivationName)} />
                <Select label="Output activation" value={outputActivation} options={activationOptions} onChange={(value) => setOutputActivation(value as ActivationName)} />
              </div>
              <Button onClick={build}>Build / apply architecture</Button>
              <p className="rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-2 text-[11px] leading-relaxed text-lab-muted">Build the topology here or in Network Builder. Enter targets below to train weights, or set weights manually in the other mode.</p>
            </div>
          </Panel>

          {mode === 'train' ? (
            <Panel title="2 · Your training examples" subtitle="Each row pairs an input vector with the output you expect.">
              <div className="space-y-3">
                <div className="overflow-x-auto rounded-card border border-lab-border/60">
                  <table className="w-full min-w-max text-left text-[11px]"><thead className="bg-lab-well text-lab-muted"><tr>
                    <th className="px-2 py-2 font-mono">#</th>
                    {inputIds.map((_, index) => <th className="px-2 py-2 font-mono" key={`x-${index}`}>X{index + 1}</th>)}
                    {outputIds.map((_, index) => <th className="px-2 py-2 font-mono" key={`y-${index}`}>Target Y{index + 1}</th>)}
                    <th className="px-2 py-2" />
                  </tr></thead><tbody>{samples.map((sample, rowIndex) => <tr key={rowIndex} className="border-t border-lab-border/40">
                    <td className="px-2 py-1.5 font-mono text-lab-muted">{rowIndex + 1}</td>
                    {inputIds.map((_, index) => <td className="px-1.5 py-1" key={`x-${index}`}><NumberInput value={sample.inputs[index] ?? 0} onChange={(value) => updateSample(rowIndex, 'inputs', index, value)} label={`Example ${rowIndex + 1} input X${index + 1}`} /></td>)}
                    {outputIds.map((_, index) => <td className="px-1.5 py-1" key={`y-${index}`}><NumberInput value={sample.target[index] ?? 0} onChange={(value) => updateSample(rowIndex, 'target', index, value)} label={`Example ${rowIndex + 1} target Y${index + 1}`} /></td>)}
                    <td className="px-2 py-1"><button type="button" className="text-lab-danger" aria-label={`Delete example ${rowIndex + 1}`} onClick={() => setSamples((current) => current.filter((_, index) => index !== rowIndex))}>Delete</button></td>
                  </tr>)}</tbody></table>
                </div>
                <div className="flex flex-wrap items-end gap-3">
                  <Button onClick={() => setSamples((current) => [...current, { inputs: new Array(inputIds.length).fill(0), target: new Array(outputIds.length).fill(0) }])}>Add example</Button>
                  <NumberField label="Learning rate" value={learningRate} min={0.001} max={8} step={0.01} onChange={setLearningRate} />
                  <NumberField label="Epochs" value={epochs} min={1} max={20000} step={100} onChange={(value) => setEpochs(Math.round(value))} />
                  <NumberField label="Class threshold" value={threshold} step={0.1} onChange={setThreshold} hint="For the accuracy display. Loss compares numeric outputs to targets." />
                  <Button variant="primary" onClick={saveAndOpenTraining} disabled={!trainRowsValid}>Save & open Training Lab</Button>
                </div>
              </div>
            </Panel>
          ) : (
            <Panel title="2 · Inputs, weights and biases" subtitle="Enter the parameters from your exercise and calculate the network response.">
              <div className="space-y-3">
                <div className="grid gap-2 sm:grid-cols-2">
                  {inputIds.map((id, index) => <NumberField key={id} label={`Input X${index + 1}`} value={predictionInputs[index] ?? 0} step={0.1} onChange={(value) => setPredictionInputs((current) => current.map((v, i) => i === index ? value : v))} />)}
                </div>
                <div className="space-y-2"><h3 className="label-xs">Connection weights</h3><div className="grid gap-2 sm:grid-cols-2">
                  {spec.connections.map((connection) => {
                    const from = spec.neurons.find((neuron) => neuron.id === connection.from)?.label ?? connection.from;
                    const to = spec.neurons.find((neuron) => neuron.id === connection.to)?.label ?? connection.to;
                    return <NumberField key={connection.id} label={`${from} → ${to}`} value={connection.weight} step={0.1} onChange={(value) => setSpec((current) => builder.setWeight(current, connection.id, value))} />;
                  })}
                </div></div>
                <div className="space-y-2"><h3 className="label-xs">Biases</h3><div className="grid gap-2 sm:grid-cols-3">
                  {computedNeurons.map((neuron) => <NumberField key={neuron.id} label={`b ${neuron.label}`} value={neuron.bias} step={0.1} onChange={(value) => setSpec((current) => builder.setBias(current, neuron.id, value))} />)}
                </div></div>
                <div className="flex flex-wrap gap-2"><Button variant="primary" onClick={calculateOutputs}>Run forward pass</Button><Button onClick={saveAndOpenSimulator}>Save & open 3D Simulator</Button></div>
                {forwardOutputs ? <div className="flex flex-wrap gap-2 rounded-card border border-lab-sage/35 bg-lab-sage/8 px-3 py-2">{forwardOutputs.map((value, index) => <span className="font-mono text-[12px] text-lab-sage" key={index}>Y{index + 1} = {value.toFixed(6)}</span>)}</div> : null}
              </div>
            </Panel>
          )}
        </div>

        <Panel title="Network parameters" subtitle="These values are saved with the problem and shared with Training Lab and 3D Simulator.">
          <div className="grid gap-3 md:grid-cols-2">
            <div className="space-y-1.5">{spec.connections.map((connection) => {
              const from = spec.neurons.find((neuron) => neuron.id === connection.from)?.label ?? connection.from;
              const to = spec.neurons.find((neuron) => neuron.id === connection.to)?.label ?? connection.to;
              return <div key={connection.id} className="flex justify-between rounded-control border border-lab-border/50 bg-lab-well px-2.5 py-1.5 font-mono text-[11px]"><span>{from} → {to}</span><span className="text-lab-accent">w = {connection.weight.toFixed(6)}</span></div>;
            })}</div>
            <div className="space-y-1.5">{computedNeurons.map((neuron) => <div key={neuron.id} className="flex justify-between rounded-control border border-lab-border/50 bg-lab-well px-2.5 py-1.5 font-mono text-[11px]"><span>b {neuron.label} · {ACTIVATIONS[neuron.activation].label}</span><span className="text-lab-gold">{neuron.bias.toFixed(6)}</span></div>)}</div>
          </div>
          {samples.length > 0 ? <div className="mt-3 overflow-x-auto rounded-card border border-lab-border/60"><table className="w-full text-left text-[11px]"><thead className="bg-lab-well text-lab-muted"><tr><th className="px-2 py-2">Example inputs</th><th className="px-2 py-2">Expected output</th><th className="px-2 py-2">Current output</th><th className="px-2 py-2">Absolute error</th></tr></thead><tbody>{samples.map((sample, rowIndex) => { const predicted = engine.predict(sample.inputs); return <tr key={rowIndex} className="border-t border-lab-border/40"><td className="px-2 py-1.5">{sample.inputs.join(', ')}</td><td className="px-2 py-1.5">{sample.target.map((value) => value.toFixed(4)).join(', ')}</td><td className="px-2 py-1.5 font-mono text-lab-accent">{predicted.map((value) => value.toFixed(6)).join(', ')}</td><td className="px-2 py-1.5">{predicted.map((value, index) => Math.abs(value - (sample.target[index] ?? 0)).toFixed(6)).join(', ')}</td></tr>; })}</tbody></table></div> : null}
        </Panel>

        {mode === 'forward' ? <Panel title="Activation functions" subtitle="Input neurons pass values through; hidden and output neurons use the selected functions.">
          <div className="grid gap-2 sm:grid-cols-2">{[...hiddenNeurons, ...engine.outputNeuronIds.map((id) => spec.neurons.find((neuron) => neuron.id === id)).filter((neuron): neuron is NonNullable<typeof neuron> => Boolean(neuron))].map((neuron) => <div key={neuron.id} className="rounded-control border border-lab-border/50 bg-lab-well px-2.5 py-2 text-[11px]"><span className="font-mono text-lab-text">{neuron.label}</span><span className="ml-2 text-lab-muted">{ACTIVATIONS[neuron.activation].label}</span><span className="mt-1 block font-mono text-lab-dim">{ACTIVATIONS[neuron.activation].formula}</span></div>)}</div>
        </Panel> : null}
      </div>
    </div>
  );
}

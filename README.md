<div align="center">
<img src="images/kumori-logo.png" width="150" />

# GPUs en contenedores y Kubernetes: acceso, compartición y optimización

**Pablo Gonzálbez Cabo**

</div>

## Abstract

Este documento analiza las principales estrategias para el uso de GPUs en entornos basados en contenedores y clústeres Kubernetes, desde el acceso al dispositivo mediante device passthrough en máquinas virtuales hasta los mecanismos de virtualización, compartición y optimización del uso concurrente de la GPU.

Se estudian tecnologías como vGPU, particionado por hardware (MIG), compartición temporal (_time-slicing_) y CUDA MPS, así como el uso de _device plugins_ para exponer GPUs a los pods de forma controlada y alineada con el modelo de recursos de Kubernetes. Asimismo, se incluyen también consideraciones prácticas sobre la viabilidad de cada enfoque en entornos de laboratorio, bare-metal y nube, destacando sus ventajas, limitaciones y casos de uso más adecuados.

Como parte del trabajo, se realiza una validación experimental en Docker y Kubernetes sobre una GPU NVIDIA Tesla T4, comparando distintos escenarios de acceso y compartición. Los resultados muestran que mecanismos como MPS pueden mejorar de forma muy significativa el _throughput_ agregado en cargas CUDA concurrentes de grano fino, aunque con menor aislamiento que alternativas como MIG o vGPU. Finalmente, se analizan las implicaciones de estos mecanismos en entornos cloud y multi-tenant, donde el control sobre el hardware es limitado.

---

## Índice

1. [Introducción](#1-introducción)
2. [Fundamentos del uso de GPU en entornos de computación acelerada](#2-fundamentos-del-uso-de-gpu-en-entornos-de-computación-acelerada)
   - 2.1 [Diferencias arquitectónicas CPU vs GPU](#21-diferencias-arquitectónicas-cpu-vs-gpu)
   - 2.2 [Ventajas en cargas paralelas](#22-ventajas-en-cargas-paralelas)
   - 2.3 [Implicaciones en entornos multi-proceso y multi-tenant](#23-implicaciones-en-entornos-multi-proceso-y-multi-tenant)
3. [Mecanismos de acceso a la GPU en contenedores y MVs](#3-mecanismos-de-acceso-a-la-gpu-en-contenedores-y-mvs)
   - 3.1 [Passthrough de dispositivo](#31-passthrough-de-dispositivo)
   - 3.2 [Acceso mediante dispositivos DRM (/dev/dri)](#32-acceso-mediante-dispositivos-drm-devdri)
   - 3.3 [NVIDIA Container Toolkit](#33-nvidia-container-toolkit)
4. [Gestión de GPU en Kubernetes](#4-gestión-de-gpu-en-kubernetes)
   - 4.1 [Componentes](#41-componentes)
     - 4.1.1 [Framework de Device Plugins](#411-framework-de-device-plugins)
     - 4.1.2 [GPU Operator](#412-gpu-operator)
   - 4.2 [Despliegue en Kubernetes](#42-despliegue-en-kubernetes)
   - 4.3 [Planificación y gestión de recursos](#43-planificación-y-gestión-de-recursos)
     - 4.3.1 [Modelo declarativo: Requests vs Limits](#431-modelo-declarativo-requests-vs-limits)
     - 4.3.2 [Clases de calidad de servicio (QoS)](#432-clases-de-calidad-de-servicio-qos)
     - 4.3.3 [Comportamiento del scheduler](#433-comportamiento-del-scheduler)
     - 4.3.4 [Contención y distribución de carga](#434-contención-y-distribución-de-carga)
     - 4.3.5 [Limitaciones del aislamiento lógico](#435-limitaciones-del-aislamiento-lógico)
5. [Compartición de GPU](#5-compartición-de-gpu)
   - 5.1 [Virtualización basada en hipervisor (vGPU)](#51-virtualización-basada-en-hipervisor-vgpu)
   - 5.2 [Particionado hardware (MIG)](#52-particionado-hardware-mig)
   - 5.3 [Multiplexación temporal (Time-Slicing)](#53-multiplexación-temporal-time-slicing)
   - 5.4 [Multiproceso CUDA (MPS)](#54-multiproceso-cuda-mps)
     - 5.4.1 [Limitaciones del modelo sin MPS](#541-limitaciones-del-modelo-sin-mps)
     - 5.4.2 [Fundamentos de CUDA Multi-Process Service (MPS)](#542-fundamentos-de-cuda-multi-process-service-mps)
     - 5.4.3 [Metodología experimental](#543-metodología-experimental)
     - 5.4.4 [Análisis de Resultados](#544-análisis-de-resultados)
     - 5.4.5 [Limitaciones observadas](#545-limitaciones-observadas)
6. [Extensión a entornos cloud y multi-tenant](#6-extensión-a-entornos-cloud-y-multi-tenant)
7. [Conclusiones](#7-conclusiones)

---

## Material de referencia

- [Referencias](#referencias)
- [Anexo A: Entorno experimental](#anexo-a-entorno-experimental)
- [Anexo B: Demostración Práctica del Uso de la GPU en Docker y Kubernetes con DRM](#anexo-b-demostración-práctica-del-uso-de-la-gpu-en-docker-y-kubernetes-con-drm)
- [Anexo C: Guía de Instalación y Configuración del NVIDIA Container Toolkit](#anexo-c-guía-de-instalación-y-configuración-del-nvidia-container-toolkit)
- [Anexo D: Guía de Instalación y Configuración del Nodo para Kubernetes](#anexo-d-guía-de-instalación-y-configuración-del-nodo-para-kubernetes)
- [Anexo E: Guía de Configuración de Time-Slicing en Kubernetes](#anexo-e-guía-de-configuración-de-time-slicing-en-kubernetes)
- [Anexo F: Guía de Configuración de MPS en Kubernetes](#anexo-f-guía-de-configuración-de-mps-en-kubernetes)
- [Anexo G: Casos de uso con capturas](#anexo-g-casos-de-uso-con-capturas)

---

# 1 Introducción

Kubernetes se ha consolidado como el estándar de facto para la orquestación de aplicaciones basadas en contenedores, proporcionando mecanismos robustos para el despliegue, escalado y gestión de cargas de trabajo distribuidas. A medida que estas cargas evolucionan, resulta cada vez más habitual la necesidad de integrar hardware especializado, como las Unidades de Procesamiento Gráfico (GPUs), para tareas de alto rendimiento.

Las GPUs desempeñan un papel clave en ámbitos como el aprendizaje automático, el procesamiento de imagen y vídeo, la computación de altas prestaciones y el renderizado. Sin embargo, su integración en Kubernetes plantea retos específicos relacionados con la asignación de recursos, el aislamiento, la compartición y la portabilidad de las aplicaciones.

Este documento explora las distintas alternativas para utilizar GPUs dentro de Kubernetes, diferenciando claramente entre enfoques orientados a entornos virtualizados y aquellos basados en contenedores. Se analizan tanto las soluciones de acceso exclusivo como los mecanismos de compartición y virtualización, poniendo especial énfasis en su aplicabilidad práctica según el tipo de infraestructura y el contexto operativo.

# 2 Fundamentos del uso de GPU en entornos de computación acelerada

## 2.1 Diferencias arquitectónicas CPU vs GPU

Las GPUs tienen como principal ventaja frente a las CPUs su capacidad para realizar procesamiento paralelo de manera mucho más eficiente. Mientras que las CPUs están optimizadas para tareas de procesamiento secuencial y operaciones de un solo hilo, las GPUs están diseñadas para manejar miles de hilos de manera simultánea, lo que las hace ideales para tareas como:

- Entrenamiento de modelos de Machine Learning (ML)

- Simulaciones de alto rendimiento (HPC)

- Procesamiento de imágenes y visión por computadora

- Renderizado de gráficos y video

En comparación con las CPUs, las GPUs pueden mejorar de forma muy significativa el rendimiento de estos tipos de tareas, ya que están equipadas con miles de núcleos diseñados para ejecutar tareas en paralelo:

```mermaid
graph LR
    subgraph CPU["CPU — Pocos núcleos potentes"]
        C1[Core 1]
        C2[Core 2]
        C3[Core 3]
        C4[Core 4]
    end

    subgraph GPU["GPU — Miles de núcleos simples"]
        G1[SM]
        G2[SM]
        G3[SM]
        G4[SM]
        G5[SM]
        G6[SM]
        G7[SM]
        G8[SM]
        G9[...]
    end

    TASK[Carga paralela] --> CPU
    TASK --> GPU
```

## 2.2 Ventajas en cargas paralelas

El principal beneficio de una GPU se manifiesta cuando la carga de trabajo puede dividirse en un gran número de operaciones independientes que se ejecutan de forma simultánea. Este modelo encaja con problemas donde los mismos cálculos deben aplicarse sobre grandes volúmenes de datos, como matrices, tensores o píxeles de una imagen.

Las GPUs implementan un modelo de ejecución masivamente paralelo basado en el paradigma SIMT (_Single Instruction, Multiple Threads_), donde múltiples hilos ejecutan la misma instrucción sobre diferentes datos. Este enfoque permite maximizar el **throughput** del sistema, priorizando el rendimiento agregado frente a la latencia individual de cada hilo.

Entre las características que hacen especialmente eficientes a las GPUs en cargas paralelas destacan:

- **Alto número de núcleos simples:** diseñados para ejecutar miles de hilos concurrentes.

- **Ocultación de latencia mediante paralelismo masivo:** cuando un grupo de hilos espera memoria, otros pueden continuar ejecutándose.

- **Gran ancho de banda de memoria:** optimizado para transferencias masivas de datos.

- **Ejecución en bloques y grids (modelo CUDA):** que permite estructurar el paralelismo de forma jerárquica.

Sin embargo, este rendimiento superior solo se alcanza cuando la carga de trabajo presenta suficiente paralelismo explotable. Aplicaciones con dependencias secuenciales fuertes o bajo grado de paralelización pueden no beneficiarse significativamente del uso de GPU.

Por tanto, el aprovechamiento eficiente de una GPU depende no solo del hardware disponible, sino también de la naturaleza algorítmica de la carga de trabajo.

Este modelo de ejecución, aunque altamente eficiente para cargas paralelas, introduce retos adicionales cuando múltiples procesos intentan compartir el mismo dispositivo físico.

## 2.3 Implicaciones en entornos multi-proceso y multi-tenant

En entornos modernos basados en contenedores y orquestadores como Kubernetes, el uso de GPUs rara vez se limita a una única aplicación ejecutándose de forma exclusiva. Es habitual que múltiples procesos, contenedores o pods intenten utilizar la misma GPU de manera concurrente.

A diferencia de la CPU, donde el sistema operativo gestiona la planificación de procesos con aislamiento relativamente fuerte y mecanismos maduros de control de recursos, la GPU no fue concebida originalmente como un recurso multi-tenant estricto. Cada proceso CUDA crea su propio contexto de ejecución, que incluye memoria asignada, colas de comandos y estado interno del dispositivo.

Cuando varios procesos compiten por la misma GPU, pueden producirse los siguientes fenómenos:

- **Contención de recursos de cómputo:** los multiprocesadores de la GPU se alternan entre kernels de distintos procesos, lo que puede introducir variabilidad en el rendimiento.

- **Competencia por memoria (VRAM):** si un proceso consume gran parte de la memoria disponible, puede impedir que otros procesos se ejecuten correctamente.

- **Overhead de cambio de contexto:** múltiples contextos independientes pueden generar costes adicionales en la gestión interna del dispositivo.

- **Rendimiento no determinista:** en ausencia de mecanismos de particionado o cuotas estrictas, el rendimiento puede variar en función de la carga global.

Estas características explican por qué la simple exposición de una GPU a varios pods no garantiza un reparto equitativo ni un comportamiento predecible. En consecuencia, han surgido distintos mecanismos para gestionar la compartición de GPUs en entornos productivos, tales como la virtualización (vGPU), el particionado hardware (MIG), la multiplexación temporal (time-slicing) o servicios de optimización como CUDA MPS.

Comprender estas implicaciones resulta fundamental para seleccionar el modelo de integración adecuado en función del nivel de aislamiento, previsibilidad y eficiencia requerido por la carga de trabajo.

# 3 Mecanismos de acceso a la GPU en contenedores y MVs

En esta sección se describen los mecanismos disponibles para dar acceso a una GPU desde el sistema operativo, ya sea en una máquina física o virtual.

- Passthrough actúa a nivel de hipervisor, asignando el dispositivo directamente a una VM.
- El acceso DRM opera a nivel de kernel, exponiendo nodos del dispositivo a contenedores en sistemas con GPUs no-NVIDIA.
- NVIDIA Container Toolkit actúa como capa de software sobre el driver, permitiendo que contenedores accedan a GPUs NVIDIA sin modificar la aplicación.

```mermaid
graph TB
    HW["🖥️ GPU Física"]

    subgraph CAPA1["Nivel Hipervisor"]
        PT["Passthrough / VFIO (asignación a VM)"]
    end

    subgraph CAPA2["Nivel Kernel / Driver"]
        DRM["Acceso DRM /dev/dri (GPUs no-NVIDIA)"]
        DRV["Driver NVIDIA"]
    end

    subgraph CAPA3["Nivel Runtime de contenedores"]
        NCT["NVIDIA Container Toolkit"]
    end

    subgraph CAPA4["Aplicación"]
        VM["Máquina Virtual"]
        CT1["Contenedor (Intel/AMD)"]
        CT2["Contenedor (NVIDIA + CUDA)"]
    end

    HW --> PT --> VM
    HW --> DRM --> CT1
    HW --> DRV --> NCT --> CT2
```

Los tres mecanismos son complementarios y aplican a contextos distintos. El entorno hardware y software utilizado para la validación experimental de este documento puede consultarse en el [Anexo A: Entorno experimental](#anexo-a-entorno-experimental).

## 3.1 Passthrough de dispositivo

Con **device passthrough**, se asigna directamente una GPU de un nodo físico a una **máquina virtual (VM)** para que tenga acceso casi nativo al dispositivo, ofreciendo el máximo rendimiento al evitar capas adicionales de virtualización de GPU. Este mecanismo se configura en el host físico mediante tecnologías como **VFIO** (_Virtual Function I/O_) en Linux, que permiten vincular dispositivos PCIe específicos a una máquina virtual concreta.

En entornos Kubernetes ejecutados directamente sobre bare-metal, la GPU puede exponerse a los pods mediante el **framework de device plugins** (recursos extendidos). Sin embargo, cuando Kubernetes se ejecuta dentro de una máquina virtual, la asignación PCI debe haberse realizado previamente en el nivel del hipervisor.

**Modalidades habituales de configuración:**

- **Asignación directa desde el host físico (VFIO PCI passthrough).**

- **Asignación gestionada por la capa de virtualización (por ejemplo, OpenStack o KVM).**

**Ventajas:**

- Acceso exclusivo y directo a la GPU.

- Rendimiento cercano al nativo.

- Previsibilidad en cargas de trabajo intensivas (entrenamiento ML, HPC, renderizado).

**Desventajas:**

- El dispositivo queda asignado en exclusiva a una única VM.

- No permite compartición simultánea salvo que se combinen otras tecnologías adicionales.

### 3.1.1 Referencia orientativa

La configuración de _PCI passthrough_ mediante VFIO en entornos KVM puede consultarse en documentación técnica especializada. De forma ilustrativa, el proceso suele implicar:

- Habilitar IOMMU en el kernel.

- Vincular el dispositivo PCI al driver `vfio-pci`.

- Configurar la máquina virtual para utilizar el dispositivo asignado.

Como ejemplo técnico orientativo, puede consultarse la guía descrita en la referencia \[1\].

### 3.1.2 Limitación en el entorno experimental

En el entorno experimental descrito en este trabajo, la infraestructura corresponde a una máquina virtual desplegada sobre OpenStack, donde la GPU NVIDIA Tesla T4 ya se encuentra expuesta al sistema operativo invitado.

Dado que no se dispone de acceso al host físico ni a la configuración del hipervisor subyacente, no es posible realizar ni modificar directamente la configuración de _PCI passthrough_. La asignación del dispositivo ha sido gestionada previamente por la infraestructura cloud.

En consecuencia, el mecanismo de _device passthrough_ se analiza en esta sección desde un punto de vista conceptual y arquitectónico, sin validación experimental directa en el entorno descrito.

## 3.2 Acceso mediante dispositivos DRM (/dev/dri)

En GPUs no NVIDIA (por ejemplo, iGPU Intel), el acceso desde contenedores suele realizarse **exponiendo al contenedor los nodos DRM** del host (p. ej., `/dev/dri/renderD128`) junto con las librerías correspondientes (VAAPI/OpenCL/Level Zero, según el caso). Este enfoque **no es _passthrough_ clásico (VFIO)**: el contenedor comparte el kernel del host y se le conceden permisos para usar el dispositivo.

En Kubernetes, este acceso se gestiona normalmente con **device plugins** (p. ej., el _Intel GPU device plugin_), que anuncian la GPU como recurso y pueden permitir distintos modos de compartición según configuración.

Para ver una demostración práctica del uso de la GPU tanto en Docker como en Kubernetes con DRM, véase el [Anexo B: Demostración Práctica del Uso de la GPU en Docker y Kubernetes con DRM](#anexo-b-demostración-práctica-del-uso-de-la-gpu-en-docker-y-kubernetes-con-drm).

## 3.3 NVIDIA Container Toolkit

En el entorno experimental basado en NVIDIA Tesla T4, el mecanismo utilizado es el uso de **NVIDIA Container Toolkit**, ya que permite que las aplicaciones accedan a la GPU con **CUDA** y otras herramientas propias de NVIDIA sin un passthrough directo.

**Funcionamiento:**

- Instalar los **drivers de NVIDIA** y el **NVIDIA Container Toolkit** en el host.

- Configurar los nodos de Kubernetes para que las GPUs estén disponibles para los contenedores.

- Ejecutar contenedores con soporte de GPU utilizando la opción '--gpus' en Docker o en la configuración de Kubernetes.

**Ventajas:**

- Integración sencilla con **Docker** y **Kubernetes**.

- Optimizado para cargas de trabajo que requieren **CUDA** y bibliotecas relacionadas, como el entrenamiento de modelos ML.

- Permite ejecutar contenedores acelerados por GPU en el nodo. La **compartición** de una misma GPU entre varios pods requiere mecanismos específicos (p. ej., _time-slicing_, MIG o MPS según el caso).

**Desventajas:**

- Requiere que el host tenga **drivers de NVIDIA** y una GPU compatible.

Para ver una demostración práctica de la instalación y configuración de NVIDIA Container Toolkit, véase el [Anexo C: Guía de Instalación y Configuración del NVIDIA Container Toolkit](#anexo-c-guía-de-instalación-y-configuración-del-nvidia-container-toolkit).

# 4 Gestión de GPU en Kubernetes

## 4.1 Componentes

El soporte de GPU en Kubernetes no forma parte del núcleo del orquestador, sino que se implementa mediante un conjunto de componentes externos que extienden su modelo de recursos.

A diferencia de CPU y memoria, las GPUs se gestionan como **recursos extendidos**, lo que requiere mecanismos adicionales para su detección, exposición y administración dentro del clúster.

En el caso de GPUs NVIDIA, la arquitectura de integración se compone de los siguientes elementos...

### 4.1.1 Framework de Device Plugins

Kubernetes incorpora un mecanismo extensible denominado **Device Plugin Framework**, cuyo objetivo es permitir que dispositivos hardware especializados (GPUs, FPGAs, NICs SR-IOV, etc.) puedan anunciarse dinámicamente al scheduler.

```mermaid
graph LR
    GPU["🖥️ GPU Física(Tesla T4)"]
    DP["Device Plugin (DaemonSet)"]
    KL["kubelet"]
    SC["Scheduler"]
    POD["Podnvidia.com/gpu: 1"]

    GPU -->|detecta| DP
    DP -->|registra recursonvidia.com/gpu| KL
    KL -->|anuncia capacidad| SC
    SC -->|asigna al nodo| POD
    DP -->|expone dispositivo| POD
```

El funcionamiento es el siguiente:

- El dispositivo físico existe en el nodo (por ejemplo, una NVIDIA Tesla T4).

- Un **device plugin** se ejecuta como pod en dicho nodo.

- El plugin se comunica con el **kubelet** mediante gRPC.

- El plugin registra un recurso extendido (por ejemplo, `nvidia.com/gpu`).

- El scheduler puede asignar dicho recurso a los pods que lo soliciten.

Este framework forma parte del diseño interno de Kubernetes y no está ligado a ningún fabricante concreto.

Para que una GPU específica pueda utilizar este mecanismo es necesario desplegar una implementación concreta del framework.

#### 4.1.1.1 Implementación específica para NVIDIA

En el caso de GPUs NVIDIA, la implementación habitual es el componente **NVIDIA Device Plugin**, que constituye la implementación oficial del Framework de Device Plugins para este fabricante.

Este componente:

- Detecta GPUs NVIDIA presentes en el nodo.

- Registra el recurso extendido `nvidia.com/gpu`.

- Gestiona la asignación del dispositivo a los contenedores solicitantes.

Cuando el plugin está correctamente desplegado, el nodo anuncia:

        Capacity:
          nvidia.com/gpu: 1

Es importante destacar que esta es **una implementación específica**. En caso de utilizar GPUs de otro fabricante (por ejemplo, Intel o AMD), sería necesario desplegar el plugin correspondiente, manteniéndose inalterado el mecanismo base proporcionado por Kubernetes.

El NVIDIA Device Plugin se despliega habitualmente como un **DaemonSet**, lo que permite su ejecución automática en todos los nodos que dispongan de GPU.

En el entorno experimental descrito, dado que únicamente un nodo cuenta con acceso a una GPU física, el DaemonSet se ejecuta exclusivamente en dicho nodo.

### 4.1.2 GPU Operator

El **NVIDIA GPU Operator** es una solución de alto nivel que automatiza la instalación y gestión de todos los componentes necesarios para habilitar GPUs en Kubernetes.

En lugar de instalar manualmente:

- Drivers NVIDIA

- NVIDIA Container Toolkit

- Device Plugin

- DCGM Exporter

- Node Feature Discovery

El operador encapsula todo el proceso en un despliegue declarativo gestionado vía Helm.

```mermaid
graph TB
    OP["⚙️ GPU Operator (Helm Chart)"]

    OP --> DP["NVIDIA Device Plugin (expone nvidia.com/gpu)"]
    OP --> NCT["NVIDIA Container Toolkit(runtime de contenedores)"]
    OP --> DM["Driver Manager (instala drivers si faltan)"]
    OP --> DCGM["DCGM Exporter (métricas de GPU)"]
    OP --> NFD["Node Feature Discovery (detecta hardware del nodo)"]
```

El GPU Operator instala y gestiona automáticamente:

- **NVIDIA Device Plugin**

- **NVIDIA Container Toolkit DaemonSet**

- **Driver Manager** (si el nodo no tiene drivers preinstalados)

- **DCGM Exporter** (monitorización de métricas GPU)

- **Node Feature Discovery (NFD)**

## 4.2 Despliegue en Kubernetes

La integración completa de una GPU NVIDIA en un clúster Kubernetes basado en K3s requiere una secuencia ordenada de pasos que abarcan:

- Verificación del driver NVIDIA.

- Preparación del sistema (swap).

- Instalación de K3s.

- Instalación del NVIDIA Container Toolkit.

- Configuración del runtime.

- Despliegue del GPU Operator (incluye el NVIDIA Device Plugin).

Para ver el procedimiento de forma detallada y los comandos concretos, véase el [Anexo D: Guía de Instalación y Configuración del Nodo para Kubernetes](#anexo-d-guía-de-instalación-y-configuración-del-nodo-para-kubernetes), basado en la guía técnica descrita en \[5\]:

```mermaid
graph LR
    A["✅ Verificar driver NVIDIA"]
    B["✅ Desactivar swap"]
    C["✅ Instalar K3s"]
    D["✅ Instalar NVIDIA Container Toolkit"]
    E["✅ Configurar runtime"]
    F["✅ Desplegar GPU Operator"]
    G["🎯 GPU disponible en Kubernetes"]

    A --> B --> C --> D --> E --> F --> G
```

## 4.3 Planificación y gestión de recursos

La gestión de GPUs en Kubernetes difiere significativamente de la gestión de recursos tradicionales como CPU y memoria. Las GPUs se exponen como **recursos extendidos**, lo que implica un modelo de asignación discreto y no sobreasignable por defecto. En esta sección se analizan los principales mecanismos de planificación y las implicaciones prácticas observadas en el entorno experimental.

### 4.3.1 Modelo declarativo: Requests vs Limits

En Kubernetes, los recursos se gestionan mediante el modelo declarativo basado en **requests** y **limits**.

En recursos tradicionales como CPU y memoria, ambos valores pueden diferenciarse: el _request_ determina la planificación inicial del pod, mientras que el _limit_ establece el máximo consumo permitido, pudiendo existir sobreasignación controlada.

Sin embargo, en el caso de recursos extendidos como `nvidia.com/gpu`, el comportamiento es distinto. Estos recursos:

- Solo admiten valores enteros.

- No permiten sobreasignación por defecto.

- Se tratan como recursos discretos.

Además, en la práctica únicamente se define el valor en `limits`, ya que Kubernetes requiere que los recursos extendidos tengan _request_ y _limit_ idénticos. Si se especifica únicamente el límite, este actúa implícitamente como ambos valores.

Por ejemplo:

        resources:
          limits:
            nvidia.com/gpu: 1

En este caso, el pod solicita y consume una unidad completa del recurso lógico anunciado por el _Device Plugin_. No existe una diferenciación efectiva entre _request_ y _limit_ para GPUs.

Este modelo simplifica la planificación, pero limita la granularidad en ausencia de mecanismos adicionales de particionado o compartición:

| Recurso     | Request ≠ Limit         | Sobreasignación | Valores      | Granularidad |
| ----------- | ----------------------- | --------------- | ------------ | ------------ |
| **CPU**     | ✅ Sí                   | ✅ Sí           | Decimales    | Alta         |
| **Memoria** | ✅ Sí                   | ❌ No           | Bytes        | Alta         |
| **GPU**     | ❌ No (request = limit) | ❌ No           | Solo enteros | Baja         |

### 4.3.2 Clases de calidad de servicio (QoS)

En situaciones de presión de memoria en el nodo, Kubernetes puede iniciar el desalojo (_eviction_) de pods con el objetivo de preservar la estabilidad del sistema. Este proceso se basa en la clasificación QoS (_BestEffort_, _Burstable_, _Guaranteed_) y en el consumo efectivo de CPU y memoria, priorizando la eliminación de aquellos pods con menor nivel de garantía.

La solicitud de `nvidia.com/gpu` no altera dicha clasificación. La QoS depende exclusivamente de CPU y memoria, por lo que no consideran la utilización de la GPU como criterio de clasificación QoS ni de prioridad de desalojo.

En consecuencia, la GPU se integra como un recurso extendido dentro del modelo general de Kubernetes, sin introducir un mecanismo específico de priorización o protección propio.

Para una gestión eficiente del uso de GPU en entornos productivos, resulta recomendable incorporar un sistema de observabilidad basado en _DCGM Exporter_, Prometheus y Grafana, que permita monitorizar métricas como la utilización del dispositivo, el consumo de VRAM o la actividad de los multiprocesadores. A partir de estas métricas pueden implementarse mecanismos de autoescalado mediante HPA o soluciones como KEDA, ya sea utilizando métricas personalizadas de GPU o, de forma más habitual, indicadores de carga a nivel de aplicación (por ejemplo, latencia o tamaño de cola). El autoescalado actúa sobre el número de réplicas de pods y no sobre la GPU en sí, por lo que su efectividad depende de la disponibilidad real de recursos GPU en el clúster.

### 4.3.3 Comportamiento del scheduler

El scheduler de Kubernetes trata los recursos extendidos como valores discretos que deben estar completamente disponibles en un nodo para que un pod pueda programarse.

En el caso experimental:

- Sin Time-Slicing: el nodo anuncia `nvidia.com/gpu: 1`.

- Con Time-Slicing (por ejemplo, 2 réplicas): el nodo anuncia `nvidia.com/gpu: 2`.

Este comportamiento del scheduler, que mantiene los pods en estado `Pending` hasta que se liberan réplicas de GPU, se puede observar en las pruebas de saturación detalladas en el Anexo [G.2: Escenarios en Kubernetes](#g2-escenarios-en-kubernetes).

El scheduler no evalúa la carga real de la GPU ni el porcentaje de utilización observado en `nvidia-smi`. Únicamente verifica la disponibilidad del recurso lógico anunciado por el _Device Plugin_.

Este comportamiento explica por qué, incluso si la GPU presenta baja utilización, un pod adicional puede quedar en estado `Pending` si el número de réplicas configuradas ha sido alcanzado.

### 4.3.4 Contención y distribución de carga

Cuando se habilita la compartición mediante Time-Slicing, múltiples pods pueden ejecutarse simultáneamente sobre la misma GPU física.

En este escenario:

- La GPU alterna la ejecución de kernels entre distintos procesos.

- No existe garantía estricta de reparto equitativo del tiempo de cómputo.

- El rendimiento individual puede degradarse de forma no lineal.

Las pruebas experimentales muestran que, aunque el throughput agregado puede mantenerse relativamente alto, el tiempo de ejecución por proceso aumenta conforme crece la contención.

El scheduler no interviene en esta fase: la distribución real del cómputo depende del driver NVIDIA y del modelo de ejecución CUDA.

### 4.3.5 Limitaciones del aislamiento lógico

La compartición basada en Time-Slicing introduce aislamiento lógico, pero no aislamiento hardware.

Entre las limitaciones observadas:

- La memoria VRAM puede convertirse en cuello de botella si una carga consume gran parte del espacio disponible.

- No existen cuotas estrictas de cómputo por pod.

- El comportamiento puede ser no determinista bajo alta contención.

A diferencia de MIG o vGPU, no se asignan particiones físicas independientes del dispositivo. Todos los procesos comparten la misma GPU y dependen de la política interna del driver para la planificación efectiva.

Por tanto, aunque Kubernetes permite gestionar la asignación lógica del recurso, el aislamiento real y la previsibilidad del rendimiento dependen del mecanismo de compartición subyacente y no exclusivamente del orquestador.

Adicionalmente, la asignación de GPU no es modificable dinámicamente una vez creado el pod. El valor de `nvidia.com/gpu` debe declararse en el manifiesto y cualquier cambio requiere la recreación del recurso. Por tanto, no existe un mecanismo nativo que permita aumentar o reducir la "potencia GPU" de un pod en tiempo de ejecución.

La elasticidad en entornos GPU se implementa habitualmente mediante estrategias externas al pod individual, tales como el autoescalado horizontal (HPA/KEDA), la definición de perfiles de despliegue con distinta asignación de GPU o el uso de mecanismos de particionado como MIG o _time-slicing_. En consecuencia, la adaptabilidad se logra a nivel arquitectónico y de planificación, no mediante reasignación dinámica del dispositivo.

Una vez comprendido cómo el scheduler gestiona los recursos, en la siguiente sección se analizan las tecnologías específicas para optimizar esta asignación mediante la segmentación del hardware.

# 5 Compartición de GPU

Los mecanismos descritos hasta ahora permiten que un contenedor o máquina virtual acceda a la GPU de forma individual. Sin embargo, en entornos productivos es habitual que múltiples cargas de trabajo necesiten usar el mismo dispositivo de forma simultánea. Esta sección cubre los mecanismos disponibles para compartir una GPU física entre varios procesos o contenedores, analizando su nivel de aislamiento, rendimiento y casos de uso recomendados.

| Mecanismo        | Aislamiento              | Rendimiento     | Hardware especial      | Compatible T4 | Recomendado para                          |
| ---------------- | ------------------------ | --------------- | ---------------------- | ------------- | ----------------------------------------- |
| **vGPU**         | ⭐⭐⭐ Fuerte (hardware) | Medio           | Sí (licencia NVIDIA)   | No            | Multi-tenant estricto, distintos clientes |
| **MIG**          | ⭐⭐⭐ Fuerte (hardware) | Alto            | Sí (Ampere o superior) | No            | Producción multi-cliente con SLA          |
| **Time-Slicing** | ⭐ Lógico                | Medio-bajo      | No                     | Sí            | Desarrollo, inferencia ligera             |
| **MPS**          | ⭐ Débil                 | ⭐⭐⭐ Muy alto | No                     | Sí            | Cargas cooperativas, grano fino           |

## 5.1 Virtualización basada en hipervisor (vGPU)

**¿Qué significa _virtualizar_ una GPU?**

La tecnología **vGPU** permite **virtualizar una GPU física** para que un hipervisor (junto con software del fabricante) exponga **varias GPUs lógicas (vGPUs)** a distintas **máquinas virtuales**. Cada vGPU se configura mediante **perfiles** que definen **límites y garantías** sobre el uso de recursos.

- **Memoria (VRAM):** cada vGPU dispone de una **cantidad de memoria de vídeo** asociada al perfil, con límites que evitan que una única instancia consuma toda la VRAM.

- **Uso de cómputo:** el fabricante aplica **políticas de reparto y priorización** del uso de los motores internos de la GPU (cómputo, copia, vídeo, etc.) entre las vGPUs, de acuerdo con el perfil configurado.

- **Aislamiento y límites:** además de VRAM, pueden imponerse **cuotas y restricciones** (por ejemplo, concurrencia o ancho de banda interno), proporcionando un nivel de aislamiento superior al de una simple compartición del dispositivo.

**Funcionamiento general de esta tecnología:**

- Se instala el software y drivers del fabricante en el host/hipervisor.

- Se configuran los perfiles vGPU y se asigna una vGPU a cada VM.

```mermaid
graph TB
    GPU["🖥️ GPU Física"]

    subgraph VGPUS["Perfiles vGPU"]
        V1["vGPU 1: 4GB VRAM Perfil A"]
        V2["vGPU 2: 4GB VRAM Perfil A"]
        V3["vGPU 3: 4GB VRAM Perfil A"]
        V4["vGPU 4: 4GB VRAM Perfil A"]
    end

    GPU --> V1
    GPU --> V2
    GPU --> V3
    GPU --> V4

    V1 --> VM1["VM 1"]
    V2 --> VM2["VM 2"]
    V3 --> VM3["VM 3"]
    V4 --> VM4["VM 4"]
```

**Ventajas:**

- Optimiza el uso de la GPU permitiendo consolidar varias VMs en una misma GPU física.

- Aporta control, límites y un aislamiento normalmente superiores a la simple compartición del dispositivo.

**Desventajas:**

- El rendimiento por VM puede verse reducido al compartirse recursos.

- Generalmente, requiere **hardware compatible** y **licencias/software del fabricante**.

#### 5.1.1 Limitación en entorno cloud gestionado (no reproducible a nivel de usuario)

La tecnología _vGPU_ requiere GPUs compatibles, soporte específico del hipervisor y, en la práctica, la instalación de software propietario del fabricante junto con licenciamiento adecuado (por ejemplo, NVIDIA vGPU Software).

En el entorno experimental de este trabajo, la máquina virtual se encuentra desplegada sobre una infraestructura OpenStack gestionada por un proveedor cloud. En este contexto, el usuario no dispone de acceso al hipervisor subyacente ni a la configuración de virtualización de la GPU física.

La GPU NVIDIA Tesla T4 ya ha sido asignada a la instancia mediante los mecanismos de la infraestructura cloud (probablemente mediante passthrough PCI o un modelo equivalente configurado por el proveedor). En consecuencia, no es posible habilitar ni modificar un esquema de virtualización vGPU desde el nivel del sistema operativo invitado.

Por tanto, la tecnología vGPU no puede ser validada experimentalmente en este entorno, ya que su activación requiere control directo sobre el hipervisor y sobre la configuración del dispositivo físico, capacidades que exceden el ámbito de un entorno cloud gestionado.

La documentación oficial oficial de NVIDIA se puede consultar en el enlace descrito en la referencia \[6\].

## 5.2 Particionado hardware (MIG)

**MIG** (_Multi-Instance GPU_) es una tecnología introducida por NVIDIA en arquitecturas Ampere y posteriores que permite **particionar una GPU física en varias instancias hardware independientes**.

Cada instancia MIG dispone de:

- Una fracción fija de **multiprocesadores (SMs)**.

- Una cantidad determinada de **memoria VRAM**.

- Recursos internos aislados (caches, motores, etc.).

A diferencia del _time-slicing_, MIG proporciona **aislamiento a nivel hardware**, lo que permite mayor previsibilidad de rendimiento y mejor separación entre cargas.

**Ventajas:**

- Rendimiento más determinista que la multiplexación temporal.

- Aislamiento fuerte entre instancias.

- Posibilidad de asignar instancias MIG como recursos independientes en Kubernetes.

**Limitaciones:**

- **Requiere GPUs compatibles (Ampere o posteriores).**

- Particionado estático: la asignación de perfiles puede generar infrautilización si no se dimensiona correctamente.

- Puede ser mutuamente excluyente con otros modos de compartición.

```mermaid
graph TB
    GPU["🖥️ GPU Física A100 / H100"]

    subgraph MIG["Instancias MIG — aislamiento hardware"]
        I1["Instancia 1: 20 SMs 10GB VRAM"]
        I2["Instancia 2: 20 SMs 10GB VRAM"]
        I3["Instancia 3: 20 SMs 10GB VRAM"]
    end

    GPU --> I1
    GPU --> I2
    GPU --> I3

    I1 --> POD1["Pod 1"]
    I2 --> POD2["Pod 2"]
    I3 --> POD3["Pod 3"]
```

#### 5.2.1 Limitación en el entorno experimental

La GPU disponible en el entorno experimental es una **NVIDIA Tesla T4** (arquitectura Turing), la cual **no soporta MIG por hardware**.

En consecuencia, no es posible habilitar ni validar experimentalmente esta tecnología en la infraestructura utilizada en este trabajo.

La documentación oficial y los detalles de configuración pueden consultarse en la referencia \[7\].

## 5.3 Multiplexación temporal (Time-Slicing)

Además de vGPU, existe la posibilidad de **compartir una GPU sin virtualizarla** en el sentido de no exponer GPUs virtuales (vGPUs) como dispositivos independientes.

En Kubernetes, esta modalidad se implementa de forma muy habitual en el ecosistema NVIDIA (por ejemplo, mediante su _device plugin_/GPU Operator). No es un concepto exclusivo de NVIDIA, pero la forma concreta de habilitarlo y sus limitaciones dependen del fabricante y del _stack_ utilizado.

En este enfoque, **varios pods comparten la misma GPU física** y el acceso al cómputo se gestiona mediante **multiplexación temporal** (_time-slicing_), es decir, alternándose en el uso de los motores de la GPU. A diferencia de vGPU, **no se presentan vGPUs como dispositivos separados** con un perfil propio por instancia.

```mermaid
sequenceDiagram
    participant A as Proceso A
    participant GPU as GPU
    participant B as Proceso B

    A->>GPU: Ejecuta kernel
    Note over GPU: ⚡ Proceso A activo
    GPU-->>A: Fin
    Note over GPU: 🔄 Cambio de contexto
    B->>GPU: Ejecuta kernel
    Note over GPU: ⚡ Proceso B activo
    GPU-->>B: Fin
    Note over GPU: 🔄 Cambio de contexto
    A->>GPU: Ejecuta kernel
    Note over GPU: ⚡ Proceso A activo
    GPU-->>A: Fin
    Note over GPU: 🔄 Cambio de contexto
    B->>GPU: Ejecuta kernel
    Note over GPU: ⚡ Proceso B activo
    GPU-->>B: Fin
```

Una consideración importante es que **el ConfigMap debe estar desplegado en el mismo namespace que el GPU Operator**.

**Limitaciones y problemas habituales:**

- **Rendimiento no determinista:** el rendimiento por pod puede variar significativamente en función de la contención y de la carga del resto de pods.

- **Sin garantías fuertes de aislamiento:** no ofrece el mismo nivel de aislamiento que vGPU (o particionado hardware). Puede ser una mala opción para _multi-tenancy_ estricto.

- **Memoria (VRAM) no necesariamente garantizada por pod:** es posible que una carga de trabajo acapare memoria y afecte a otras si no se controlan límites de aplicación.

- **Sobresuscripción implica degradación:** habilitar más "réplicas" de GPU permite más concurrencia, pero no multiplica el rendimiento total disponible.

- **Compatibilidades y modo de operación:** según la configuración, puede ser mutuamente excluyente con otras modalidades de particionado/aislamiento en la misma GPU.

**Cuándo tiene sentido:** inferencia ligera, desarrollo, o cargas con uso intermitente de GPU.

**Cuándo evitarlo:** entrenamiento pesado o trabajos sostenidos que requieran rendimiento estable y predecible.

**Dudas comunes:**

- **¿Los pods y el ConfigMap pueden estar en namespaces diferentes?:** lo único que debe estar en el mismo namespace es el ConfigMap y el GPU Operator.

- **¿Qué pasa si configuramos el Time Slicing para 4 pods y se intentan crear 5?:** que el último pod se quedará pending.

Ambas situaciones pueden observarse en las **Figuras 1, 2, 3 y 4**, donde se muestran tanto la correcta asignación de pods en distintos namespaces como el límite efectivo impuesto por la configuración de réplicas.

<div align="center">

<img src="images/6k8s/1.png" />

_Figura 1: Creación de recursos y verificación_

</div>
<div align="center">

<img src="images/6k8s/2.png" />

_Figura 2: Creación de pods superando el límite efectivo de asignación de GPU._

</div>
<div align="center">

<img src="images/6k8s/3.png" />

_Figura 3: Comprobación de estado Pending en el último pod creado._

</div>
<div align="center">

<img src="images/6k8s/4.png" />

_Figura 4: Error concreto al intentar asignar el recurso GPU._

</div>

> **Nota sobre la habilitación de GPU Sharing (Time-Slicing):**
> El ecosistema NVIDIA permite habilitar la compartición temporal de una GPU mediante la configuración de _GPU Sharing_ en el **GPU Operator**. Este mecanismo no crea dispositivos virtuales independientes (como vGPU), sino que permite que múltiples pods soliciten el mismo recurso físico mediante una sobresuscripción controlada.
> En este modelo, el _NVIDIA Device Plugin_ anuncia múltiples "réplicas" del recurso `nvidia.com/gpu`, aun cuando físicamente solo exista una GPU. Internamente, la ejecución se gestiona mediante multiplexación temporal sobre los motores de cómputo del dispositivo.

> **Nota importante sobre réplicas**
> En _time-slicing_, aumentar el número de _replicas_ no incrementa la capacidad física de la GPU. Las réplicas representan "slots" lógicos que permiten planificar más pods, pero todos comparten la misma GPU. Por tanto, asignar `nvidia.com/gpu: 2` a un pod no equivale a disponer de una GPU con el doble de rendimiento; implica que la aplicación verá dos dispositivos lógicos y, si pretende aprovecharlos, deberá gestionarlos explícitamente como un escenario multi-GPU.

Para ver una demostración práctica de la configuración de Time-Slicing con ejemplos de ejecución, véase el [Anexo E: Guía de Configuración de Time-Slicing en Kubernetes](#anexo-e-guía-de-configuración-de-time-slicing-en-kubernetes).

## 5.4 Multiproceso CUDA (MPS)

El servicio de multiproceso de NVIDIA, conocido como **MPS** (_Multi-Process Service_), representa una evolución sobre el modelo de compartición temporal (_time-slicing_). Mientras que el _time-slicing_ alterna la ejecución de procesos en la GPU mediante ráfagas de tiempo, introduciendo latencias de cambio de contexto, MPS permite que múltiples procesos CUDA compartan simultáneamente los recursos de hardware de la GPU, como los multiprocesadores de flujo (SM) y los motores de copia.

Arquitectónicamente, MPS sustituye el modelo de un contexto por proceso por un servidor MPS que actúa como intermediario. Los procesos clientes se conectan a este servidor, el cual multiplexa sus peticiones de trabajo hacia la GPU. Esto permite que kernels de diferentes procesos se ejecuten de forma concurrente en el mismo hardware, logrando un aprovechamiento del **throughput** mucho más cercano al límite físico del dispositivo.

Las principales ventajas que aporta este modelo frente al uso exclusivo o por tiempo compartido son:

- **Reducción de latencia:** Se elimina el tiempo de cambio de contexto (_context switching_) entre procesos independientes.

- **Aumento de utilización:** Permite que kernels pequeños que no saturan los multiprocesadores (SM) de la GPU se ejecuten en paralelo, aprovechando los recursos ociosos.

- **Transparencia:** No requiere modificar el código de las aplicaciones CUDA originales para beneficiarse del paralelismo masivo.

```mermaid
graph TB
    subgraph SIN["❌ Sin MPS — Serialización"]
        direction TB
        P1A["Proceso 1 (contexto propio)"]
        P2A["Proceso 2 (contexto propio)"]
        P3A["Proceso 3 (contexto propio)"]
        GPUA["GPU (un proceso cada vez)"]
        P1A -->|turno 1| GPUA
        P2A -->|turno 2| GPUA
        P3A -->|turno 3| GPUA
    end

    subgraph CON["✅ Con MPS — Paralelismo"]
        direction TB
        P1B["Proceso 1"]
        P2B["Proceso 2"]
        P3B["Proceso 3"]
        MPS["Servidor MPS (contexto compartido)"]
        GPUB["GPU (kernels solapados)"]
        P1B --> MPS
        P2B --> MPS
        P3B --> MPS
        MPS -->|simultáneo| GPUB
    end
```

### 5.4.1 Limitaciones del modelo sin MPS

En el modelo de ejecución estándar de NVIDIA, cada proceso que requiere uso de la GPU crea su propio contexto CUDA independiente. Esto implica que la GPU gestiona cada proceso de forma aislada, alternando el acceso a los recursos de cómputo mediante un esquema de compartición temporal (_time-slicing_).

Las principales limitaciones de este enfoque son:

- **Overhead de contexto:** El intercambio constante entre contextos genera una penalización en el rendimiento debido a la gestión de memoria y registros.

- **Recursos infrautilizados:** Si un kernel CUDA es pequeño y no ocupa todos los Multiprocesadores de Flujo (SM), el resto de la GPU queda ociosa, ya que el _time-slicing_ no permite que kernels de distintos contextos se ejecuten simultáneamente.

- **Serialización:** Con múltiples procesos concurrentes, el tiempo total de ejecución escala de forma casi lineal, penalizando el _throughput_ agregado del sistema.

### 5.4.2 Fundamentos de CUDA Multi-Process Service (MPS)

CUDA MPS es una implementación cliente-servidor de la API de CUDA que permite que múltiples procesos compartan un único contexto de hardware en la GPU. Al actuar como un intermediario, el servidor MPS permite que las peticiones de distintos procesos se multiplexen.

Las ventajas clave que aporta MPS son:

- **Solapamiento de kernels:** Permite que kernels de diferentes procesos se ejecuten al mismo tiempo en diferentes SM del mismo dispositivo.

- **Reducción de latencia:** Al eliminar los cambios de contexto de hardware, la transición entre tareas es inmediata.

- **Eficiencia en cargas ligeras:** Es especialmente efectivo cuando se lanzan muchos procesos pequeños que, de otro modo, infrautilizarían la capacidad paralela de la arquitectura.

### 5.4.3 Metodología experimental

Para validar estas ventajas, se ha diseñado un benchmark de computación intensiva en CUDA. Se han comparado dos escenarios con una carga de 15 procesos concurrentes:

- **Escenario A (Sin MPS):** Ejecución nativa donde la GPU serializa los 15 contenedores.

- **Escenario B (Con MPS):** Ejecución con el servidor MPS activo y visibilidad desde los contenedores.

### 5.4.4 Análisis de Resultados

Para ver una demostración práctica de la Implementación de MPS en Kubernetes con ejemplos de ejecución, véase el [Anexo F: Guía de Configuración de MPS en Kubernetes](#anexo-f-guía-de-configuración-de-mps-en-kubernetes).

Con el fin de validar la eficiencia de MPS, en esta demostración práctica se ha estructurado el experimento en tres fases: preparación del entorno, construcción de la carga de trabajo y ejecución concurrente de 15 réplicas.

Los resultados obtenidos demostraron una mejora radical en el rendimiento al activar el servidor (**Figuras 5 y 6**).

<div align="center">

<img src="images/8mps/15-sin.png" />

_Figura 5: Ejecución de 15 réplicas SIN MPS (Serialización - 36.4s)_

</div>
<div align="center">

<img src="images/8mps/15-con.png" />

_Figura 6: Ejecución de 15 réplicas CON MPS (Paralelismo - 3.3s)_

</div>

Como se observa en las capturas, el tiempo total (_real time_) se redujo de **36.438s** a **3.316s**. Esta mejora del **1100%** confirma que MPS permite escalar el número de procesos sin aumentar proporcionalmente el tiempo de respuesta.

Para un análisis profundo de la monitorización de procesos y el aprovechamiento del hardware bajo escenarios de alta concurrencia, véase el Anexo [G.3: Escenarios combinados Docker y Kubernetes](#g3-escenarios-combinados-docker-y-kubernetes).

El incremento en el **throughput agregado** es consecuencia de la eliminación de la espera activa. Al permitir el solapamiento de kernels, la GPU se mantiene en un estado de utilización cercana al 100% de forma sostenida. Este modelo es óptimo para kernels pequeños, permitiendo un escalado casi perfecto hasta llegar al límite físico de la VRAM o de los registros disponibles.

### 5.4.5 Limitaciones observadas

A pesar de su rendimiento, se han identificado las siguientes limitaciones:

- **Aislamiento débil:** Los procesos compiten por los recursos globales; no existe un aislamiento estricto de memoria como en MIG.

- **Fallas en cascada:** Un error crítico en un proceso puede afectar la estabilidad del servidor MPS compartido.

- **Ámbito técnico:** No soluciona cuellos de botella fuera del pipeline de CUDA (como el planificador de Kubernetes o unidades NVENC).

# 6 Extensión a entornos cloud y multi-tenant

La aplicación de los resultados de este trabajo en entornos _cloud_ y escenarios _multi-tenant_ requiere equilibrar la eficiencia de cómputo con el aislamiento de recursos. A diferencia del entorno controlado de este estudio, la nube impone restricciones según el nivel de acceso al hardware:

- **Limitaciones en Cloud Gestionado:** En máquinas virtuales (como OpenStack o AWS EC2), el usuario suele carecer de acceso al hipervisor, lo que invalida el uso de _vGPU_ o _MIG_ a menos que el proveedor los entregue ya particionados. La estrategia más realista es la compartición lógica en el nodo.

- **Compromiso entre Aislamiento y Eficiencia:**
  - **MIG/vGPU:** Son preferibles para _multi-tenancy_ estricto (diferentes clientes), ya que ofrecen aislamiento por hardware.

  - **MPS:** Como se ha demostrado experimentalmente, es la opción óptima para maximizar el _throughput_ de kernels pequeños, pero implica un **aislamiento débil**. Su uso en producción se recomienda para aplicaciones cooperativas o cargas de un mismo dominio administrativo.

- **Gobernanza en Kubernetes:** Para que la compartición sea viable, es imperativo complementar el despliegue con políticas de _ResourceQuotas_, _Taints/Tolerations_ y observabilidad detallada (vía DCGM Exporter). Esto evita que un _tenant_ acapare la capacidad de cómputo compartida mediante MPS o _time-slicing_.

```mermaid
graph TB
    subgraph K8S["Clúster Kubernetes"]
        subgraph NS1["Namespace: team-mlResourceQuota: 2 GPUs"]
            POD1["Pod A: 1 GPU"]
            POD2["Pod B: 1 GPU"]
            POD3["Pod C: ❌ BLOQUEADO (quota agotada)"]
        end

        subgraph NS2["Namespace: team-dataResourceQuota: 1 GPU"]
            POD4["Pod D1 GPU"]
        end

        GPU["🖥️ GPU Física (Tesla T4)"]
        TS["Time-Slicing: 3 réplicas lógicas"]

        GPU --> TS
        TS --> POD1
        TS --> POD2
        TS --> POD4
    end
```

La planificación declarativa de Kubernetes permite escalar estas soluciones, pero la elección del mecanismo depende del balance deseado entre el rendimiento agregado (MPS) y la previsibilidad del servicio (MIG).

Es importante matizar que las ResourceQuotas limitan cuántas unidades lógicas de GPU puede reclamar un namespace, pero no garantizan aislamiento de cómputo ni de memoria dentro del dispositivo. Para entornos donde el aislamiento real es un requisito, las quotas deben combinarse con MIG o vGPU. Asimismo, los Taints/Tolerations reservan nodos para tenants específicos pero pueden ser evadidos en entornos donde los tenants tienen acceso directo al plano de control. Para más detalle sobre estrategias de multi-tenancy con GPU en Kubernetes, véase [9] y [10].

# 7 Conclusiones

Este trabajo confirma una tesis fundamental para la ingeniería de plataformas: **Kubernetes resuelve la planificación lógica de la GPU, pero la eficiencia real del cómputo es una decisión de arquitectura de software**. La previsibilidad y el rendimiento final no dependen del orquestador, sino de la sintonía entre el mecanismo de acceso, el modelo de compartición (MPS, MIG, vGPU) y el perfil de la carga de trabajo.

Tras la validación experimental, se extraen las siguientes conclusiones:

1. **El acceso al dispositivo condiciona todo lo demás:** la elección entre passthrough, DRM o NVIDIA Container Toolkit depende del nivel de control disponible sobre la infraestructura. En entornos cloud gestionados esta decisión ya ha sido tomada por el proveedor, lo que limita las opciones de optimización posteriores.

2. **MPS como multiplicador de capacidad:** Los resultados son determinantes; en cargas concurrentes de grano fino, MPS reduce el tiempo de finalización de 36s a 3s. Esta mejora del 1100% en el _throughput_ agregado posiciona a MPS como la tecnología clave para rentabilizar hardware infrautilizado.

3. **Límites de la optimización por software:** La eficacia de MPS está ligada al solapamiento de kernels. En aplicaciones que saturan masivamente los SM (_Streaming Multiprocessors_) o el ancho de banda de memoria, el beneficio se diluye. Por tanto, la configuración debe ser específica para perfiles de inferencia o preprocesado, y no una política ciega del clúster.

4. **Aislamiento vs. Densidad:** Se confirma que maximizar la densidad mediante _time-slicing_ o MPS degrada el aislamiento. Para entornos _multi-tenant_ con SLAs críticos o clientes externos, la compartición lógica debe ceder ante el particionamiento hardware (MIG/vGPU) para garantizar la estabilidad del servicio.

5. **Realismo técnico en entornos Cloud:** La imposibilidad de gestionar el hipervisor en nubes públicas (como el entorno OpenStack/T4 probado) convierte a las soluciones de software en la única vía de optimización real. Este trabajo documenta que, ante la falta de control sobre PCI-passthrough o MIG, MPS es la herramienta más potente.

6. **Necesidad de observabilidad profunda:** El recurso `nvidia.com/gpu` es una métrica "ciega". Para operar GPUs compartidas en producción, es obligatorio implementar telemetría de bajo nivel (DCGM) que capture la contención de cómputo y el uso real de VRAM, datos que Kubernetes ignora por defecto.

```mermaid
graph TD
    START["¿Qué mecanismo usar?"]
    START --> Q1{"¿Tienes control sobre el hipervisor?"}

    Q1 -->|Sí| Q2{"¿Necesitas aislamiento hardware estricto?"}
    Q1 -->|No — entorno cloud| REC_CLOUD["✅ MPS o Time-Slicing (única vía disponible)"]

    Q2 -->|Sí — distintos clientes| REC1["✅ vGPU o MIG"]
    Q2 -->|No — mismo dominio| Q3{"¿Tipo de carga?"}

    Q3 -->|Muchos procesos pequeños| REC3["✅ MPS"]
    Q3 -->|Uso intermitente o desarrollo| REC4["✅ Time-Slicing"]
    Q3 -->|Entrenamiento pesado| REC5["✅ Acceso exclusivo"]
```

> **Estrategia de adopción recomendada:**
>
> - **Entornos de Desarrollo y Microservicios:** Implementación inmediata de **MPS** para optimizar costes de infraestructura.
> - **Cargas de Entrenamiento Pesado:** Mantener **acceso exclusivo** para evitar cuellos de botella por contención.
> - **Producción Multi-cliente:** Migración a nodos con soporte **MIG** para garantizar aislamiento de memoria por hardware.
> - **Entornos Cloud Gestionados:** Priorizar **MPS** o _time-slicing_ como única vía de optimización real cuando el proveedor no ofrece MIG ni vGPU particionado.
>
> En síntesis, este estudio demuestra que es posible alcanzar niveles de eficiencia significativos en GPUs containerizadas, siempre que la estrategia de acceso y compartición se alinee con el compromiso entre rendimiento y aislamiento exigido por el contexto operativo.

# Referencias

\[1\] T. M. M., \*Passing an Intel GPU to a Linux KVM Virtual Machine\*, disponible en: <https://blog.tmm.cx/2020/05/15/passing-an-intel-gpu-to-a-linux-kvm-virtual-machine/>

\[2\] NVIDIA, \*Tesla Driver Installation Guide\*, disponible en: <https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/index.html>

\[3\] NVIDIA, \*NVIDIA Container Toolkit -- Install Guide\*, disponible en: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>

\[4\] NVIDIA, \*NVIDIA Container Toolkit Sample Workload\*, disponible en: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html>

\[5\] Atlantic.net, \*How to Install K3s with NVIDIA GPU Operator on Ubuntu 22.04\*, disponible en: <https://www.atlantic.net/gpu-server-hosting/how-to-install-k3s-with-nvidia-gpu-operator-on-ubuntu-22-04/>

\[6\] NVIDIA \*NVIDIA vGPU Documentation Hub (guías oficiales)\*, disponible en: <https://docs.nvidia.com/vgpu/index.html>

\[7\] NVIDIA, \*Multi-Instance GPU User Guide\*, disponible en: <https://docs.nvidia.com/datacenter/tesla/mig-user-guide/index.html>

\[8\] NVIDIA, \*Multi-Process Service (MPS) User Guide\*, disponible en: <https://docs.nvidia.com/deploy/mps/introduction.html#starting-the-mps-controller>

\[9\] Kubernetes, \*Resource Quotas\*, disponible en:
https://kubernetes.io/docs/concepts/policy/resource-quotas/

\[10\] vcluster.com, \*GPU Multitenancy in Kubernetes: Strategies & Best Practices\*,
disponible en: https://www.vcluster.com/blog/gpu-multitenancy-kubernetes-strategies

# Anexos

## Anexo A: Entorno experimental

### A.1 Infraestructura hardware

El entorno experimental se ha desplegado sobre una máquina virtual provisionada en una infraestructura OpenStack (OASIX), ejecutándose sobre hipervisor KVM. El sistema identifica como fabricante _OpenStack Foundation_ y producto _OpenStack Nova_, confirmando un entorno completamente virtualizado.

La máquina virtual dispone de los siguientes recursos asignados:

- **CPU:** 10 vCPUs sobre arquitectura AMD EPYC-Genoa.

- **Memoria RAM:** 25 GiB asignados a la instancia.

- **GPU:** 1 NVIDIA Tesla T4 con 15 GiB de memoria de vídeo (VRAM), accesible desde el sistema operativo invitado.

La GPU se encuentra correctamente reconocida por el sistema mediante el driver NVIDIA, con soporte para CUDA 13.1, verificado a través de la herramienta `nvidia-smi`. No se detectan procesos activos sobre la GPU en el estado inicial del entorno.

### A.2 Configuración software y drivers

El sistema operativo desplegado es **Ubuntu 22.04.5 LTS**, ejecutándose sobre el kernel Linux 5.15.0-170-generic.

En cuanto a la capa de contenedorización y orquestación, el entorno se compone de:

- **Docker:** versión 29.2.1.

- **Container runtime:** containerd (v2.1.5-k3s1), integrado en la distribución Kubernetes utilizada.

- **Kubernetes:** distribución ligera K3s, versión v1.34.4+k3s1.

El acceso a la GPU desde Kubernetes se gestiona mediante el recurso extendido `nvidia.com/gpu`, expuesto por el correspondiente _device plugin_ de NVIDIA. En el estado base del entorno experimental, la GPU física se encuentra disponible para planificación por parte del scheduler de Kubernetes.

## Anexo B: Demostración Práctica del Uso de la GPU en Docker y Kubernetes con DRM

### B.1 Demostración práctica: uso de iGPU Intel en Docker con VAAPI

A continuación se muestra una demostración mínima del acceso a una GPU integrada Intel desde un contenedor Docker, utilizando VAAPI para realizar una codificación de vídeo por hardware.

#### B.1.1 Arranque del contenedor con acceso al dispositivo DRM

Se lanza un contenedor Ubuntu (como se muestra en la **Figura 7**) exponiendo explícitamente el nodo de renderizado de la GPU del host:

        docker run -it --device /dev/dri/renderD128 ubuntu:latest

Este nodo (`renderD128`) es el recomendado para cargas de cómputo y multimedia, ya que no requiere acceso privilegiado a la GPU.

<div align="center">

<img src="images/dev-dri/docker/1.png" />

_Figura 7: Arranque del contenedor_

</div>

#### B.1.2 Instalación de dependencias dentro del contenedor

Dentro del contenedor se instalan las herramientas necesarias para probar VAAPI:

        apt update
        apt install -y ffmpeg

#### B.1.3 Codificación de vídeo por hardware (VAAPI)

Se ejecuta una prueba de codificación H.264 usando la GPU, generando una señal de vídeo sintética (como se muestra en la **Figura 8**):

        ffmpeg \
          -vaapi_device /dev/dri/renderD128 \
          -f lavfi -i testsrc=duration=60:size=1920x1080:rate=60 \
          -vf 'format=nv12,hwupload' \
          -c:v h264_vaapi \
          out_big.mp4

La presencia del encoder `h264_vaapi` confirma que la codificación se realiza mediante aceleración por hardware, sin utilizar la CPU para el proceso principal.

<div align="center">

<img src="images/dev-dri/docker/2.png" />

_Figura 8: Ejecución de la codificación de vídeo_

</div>

#### B.1.4 Monitorización de la GPU desde el host

De forma paralela, en el host puede observarse la actividad de la iGPU mediante:

        sudo intel_gpu_top

Durante la ejecución del comando anterior se aprecia carga en el motor _Video_, lo que confirma el uso real de los bloques dedicados de codificación de la GPU Intel (como se muestra en las **Figuras 9 y 10**):

<div align="center">

<img src="images/dev-dri/docker/3.png" />

_Figura 9: Ejecución SIN carga de trabajo_

</div>
<div align="center">

<img src="images/dev-dri/docker/4.png" />

_Figura 10: Ejecución CON carga de trabajo_

</div>

> **Nota sobre compatibilidad y detección de la GPU:**
> La demostración presentada se ha realizado sobre un sistema con GPU integrada Intel compatible con VAAPI. En otros equipos, la GPU disponible, los nodos DRM expuestos y las tecnologías de aceleración por hardware pueden diferir en función del fabricante, modelo y controladores instalados.
>
> Para identificar la GPU presente en un sistema Linux, pueden utilizarse los siguientes comandos en el host:
>
> ```bash
> lspci | grep -i vga
> ```
>
> Asimismo, la presencia de nodos DRM puede verificarse mediante:
>
> ```bash
> ls -l /dev/dri/
> ```
>
> En sistemas con GPUs no Intel (por ejemplo, AMD o NVIDIA), los mecanismos de acceso desde contenedores, los dispositivos expuestos y las APIs de aceleración (VAAPI, NVENC, ROCm, etc.) pueden requerir configuraciones adicionales o diferir sustancialmente de las mostradas en este ejemplo.

#### B.1.5 Resultado

Esta prueba demuestra que, sin necesidad de _passthrough_ PCI ni drivers propietarios, un contenedor Docker puede utilizar eficazmente una iGPU Intel compartiendo el kernel del host y accediendo a los nodos DRM correspondientes.

### B.2 Demostración práctica: uso de iGPU Intel en Kubernetes con MicroK8s e Intel GPU Device Plugin

En este apartado se describe el procedimiento para habilitar y consumir una GPU integrada Intel (iGPU) desde Kubernetes mediante el mecanismo estándar de _Device Plugins_. El despliegue se realiza sobre un clúster _MicroK8s_ ejecutado directamente sobre el sistema anfitrión, evitando soluciones basadas en Kubernetes-in-Docker y permitiendo el acceso real a los dispositivos DRM del host bajo `/dev/dri`.

A diferencia de configuraciones más complejas orientadas a entornos multinodo, el procedimiento presentado prioriza la simplicidad y la fiabilidad en un escenario de laboratorio de nodo único, permitiendo la ejecución de cargas de trabajo arbitrarias en pods que soliciten explícitamente el recurso GPU.

#### B.2.1 Requisitos del host

Se asume un sistema Linux con una iGPU Intel funcional y el driver del kernel correspondiente cargado (típicamente `i915`). Asimismo, deben existir los nodos DRM expuestos por el kernel bajo `/dev/dri`, en particular el nodo de renderizado `renderD128`, recomendado para cargas de cómputo y multimedia.

Verificación en el host:

        ls -l /dev/dri
        lsmod | grep -E "i915|xe" || true

#### B.2.2 Instalación de MicroK8s

El clúster Kubernetes se despliega mediante _MicroK8s_, el cual se ejecuta directamente sobre el host sin introducir capas adicionales de virtualización:

        sudo snap install microk8s --classic
        sudo microk8s status --wait-ready

#### B.2.3 Configuración de permisos y acceso a kubectl

Para evitar problemas derivados del uso de `sudo` y del fichero _kubeconfig_ del usuario `root`, se recomienda añadir el usuario actual al grupo `microk8s` y ajustar los permisos del directorio `~/.kube`:

        sudo usermod -a -G microk8s $USER
        sudo mkdir -p ~/.kube
        sudo chown -R $USER ~/.kube
        newgrp microk8s

A continuación, se exporta la configuración del clúster y se verifica el acceso:

        microk8s config > ~/.kube/config
        kubectl get nodes

La aparición del nodo en estado `Ready` confirma que el clúster está operativo.

#### B.2.4 Despliegue del Intel GPU Device Plugin (configuración base)

Para exponer la iGPU Intel como un recurso gestionado por Kubernetes, se despliega el _Intel GPU Device Plugin_ utilizando su manifiesto base. Esta configuración evita dependencias adicionales como _Node Feature Discovery_ (NFD), garantizando un despliegue robusto y reproducible en un clúster de nodo único.

        kubectl apply -f \
        https://raw.githubusercontent.com/intel/intel-device-plugins-for-kubernetes/
        v0.34.1/deployments/gpu_plugin/base/intel-gpu-plugin.yaml

Una vez aplicado el manifiesto, se comprueba que el _DaemonSet_ y su pod asociado se encuentran en ejecución:

        kubectl get ds -A | grep intel
        kubectl get pods -A | grep intel

#### B.2.5 Verificación del recurso GPU en el nodo

Con el plugin en ejecución, la iGPU Intel queda registrada como un recurso extendido del nodo. Este recurso suele aparecer como `gpu.intel.com/i915` en sistemas con driver `i915`:

        NODE=$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')
        kubectl describe node "$NODE" | egrep -i 'gpu\.intel\.com'

#### B.2.6 Uso de la GPU desde un Pod genérico

Para ejecutar cargas de trabajo arbitrarias que utilicen la iGPU Intel, basta con solicitar explícitamente el recurso en la definición del pod. El siguiente ejemplo muestra un pod genérico basado en Ubuntu, equivalente al uso interactivo de un contenedor Docker con acceso al dispositivo DRM:

        apiVersion: v1
        kind: Pod
        metadata:
          name: ubuntu-gpu-shell
        spec:
          restartPolicy: Never
          securityContext:
            supplementalGroups:
              - 992
          containers:
            - name: ubuntu
              image: ubuntu:latest
              stdin: true
              tty: true
              command: ["bash"]
              resources:
                limits:
                  gpu.intel.com/i915: 1

Al solicitar el recurso `gpu.intel.com/i915`, Kubernetes garantiza la asignación de la iGPU Intel al pod y la exposición automática de los dispositivos DRM correspondientes dentro del contenedor. La ejecución correcta del pod y la visualización del nodo `renderD128` desde el interior del contenedor confirman que la GPU ha sido asignada y es accesible (como se observa en la **Figura 11**).

Los comandos son:

        kubectl apply -f simplePod.yml
        kubectl exec -it ubuntu-gpu-shell -- bash
        ls -l /dev/dri

<div align="center">

<img src="images/dev-dri/k8s/1.png" />

_Figura 11: Ejecución del pod interactivo y visualización del nodo renderD128_

</div>

#### B.2.7 Prueba funcional con carga real (VAAPI)

Como demostración de uso real de la GPU, se despliega un _Job_ que realiza una codificación sintética mediante VAAPI utilizando FFmpeg: Como demostración de uso real de la GPU, se ha realizado la misma prueba que en el ejemplo de Docker con los comandos:

        apt update
        apt install -y ffmpeg intel-media-va-driver libva2
        ffmpeg \
          -vaapi_device /dev/dri/renderD128 \
          -f lavfi -i testsrc=duration=60:size=1920x1080:rate=60 \
          -vf 'format=nv12,hwupload' \
          -c:v h264_vaapi -f null -

En las **Figuras 12 y 13** se muestran evidencias de la carga real de la ejecución sobre la GPU del host:

<div align="center">

<img src="images/dev-dri/k8s/2.png" />

_Figura 12: Ejecución SIN carga de trabajo_

</div>
<div align="center">

<img src="images/dev-dri/k8s/3.png" />

_Figura 13: Ejecución CON carga de trabajo_

</div>

#### B.2.8 Resultado

Mediante el uso de MicroK8s y el Intel GPU Device Plugin en su configuración base, Kubernetes expone la iGPU Intel como un recurso nativo del clúster. Este enfoque permite ejecutar cargas de trabajo heterogéneas en pods arbitrarios, de forma controlada, reproducible y alineada con las buenas prácticas del orquestador, sin recurrir a soluciones ad-hoc basadas en la exposición manual de dispositivos del host.

### B.3 Contexto de validación experimental

La demostración basada en dispositivos DRM y el Intel GPU Device Plugin ha sido validada experimentalmente en un entorno independiente compuesto por un equipo portátil con iGPU Intel integrada y acceso directo al kernel del host.

Este escenario permitió verificar el funcionamiento del modelo de exposición de nodos `/dev/dri` tanto en Docker como en Kubernetes (MicroK8s), confirmando la correcta asignación y uso de la GPU desde contenedores.

Sin embargo, el mecanismo de _device passthrough_ mediante VFIO no ha podido validarse experimentalmente en dicho equipo, ya que el portátil dispone de una única iGPU utilizada por el sistema anfitrión, lo que impide su desasociación sin dejar el host en modo _headless_.

Asimismo, en el entorno principal de este trabajo (máquina virtual sobre infraestructura OpenStack con GPU NVIDIA Tesla T4), el acceso al dispositivo ya se encuentra gestionado a nivel de infraestructura, por lo que el passthrough PCI no resulta aplicable desde el nivel del usuario invitado.

En consecuencia, las distintas técnicas descritas se presentan como mecanismos arquitectónicos complementarios, cuya validación práctica depende del nivel de control disponible sobre la infraestructura subyacente.

## Anexo C: Guía de Instalación y Configuración del NVIDIA Container Toolkit

### C.1 Instalación del driver NVIDIA

La instalación del driver depende de la distribución Linux utilizada y de la GPU concreta. En este entorno (Ubuntu 22.04.5 LTS), se utilizó el paquete recomendado para entornos servidor:

        sudo apt install -y nvidia-driver-535-server

La correcta detección del dispositivo se verificó mediante:

        nvidia-smi

La instalación se realizó siguiendo la documentación oficial \[2\].

### C.2 Instalación del NVIDIA Container Toolkit

#### C.2.1 Instalación de dependencias

        sudo apt-get update && sudo apt-get install -y --no-install-recommends \
           curl \
           gnupg2

#### C.2.2 Configuración del repositorio

        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
          && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
            sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
            sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

No se habilitaron paquetes experimentales, manteniendo la rama estable del repositorio.

#### C.2.3 Instalación de los paquetes

        sudo apt-get update

        export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.18.2-1
          sudo apt-get install -y \
              nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
              nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
              libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
              libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}

La instalación se realizó siguiendo la documentación oficial \[3\].

### C.3 Configuración del runtime de contenedores

        sudo nvidia-ctk runtime configure --runtime=docker
        sudo systemctl restart docker

### C.4 Validación en Docker

Para verificar el acceso a la GPU:

        sudo docker run --rm --gpus all ubuntu nvidia-smi

La validación se realizó siguiendo el ejemplo oficial \[4\].

## Anexo D: Guía de Instalación y Configuración del Nodo para Kubernetes

### D.1 Verificación del driver NVIDIA

Antes de integrar la GPU en Kubernetes es imprescindible verificar que el sistema reconoce correctamente el dispositivo:

        nvidia-smi

Este paso ya fue validado previamente en la Sección correspondiente a la instalación del driver NVIDIA.

### D.2 Desactivación del swap

Kubernetes requiere que el swap esté deshabilitado:

        sudo swapoff -a

Este requisito es obligatorio para el correcto funcionamiento del kubelet.

### D.3 Instalación de K3s

Se instala la distribución ligera de Kubernetes mediante:

        curl -sfL https://get.k3s.io | sh -

Verificación del servicio:

        systemctl status k3s

Una vez activo, se exporta la configuración para poder utilizar kubectl:

        export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
        kubectl get nodes

La aparición del nodo en estado `Ready` confirma que el clúster está operativo.

### D.4 Instalación del NVIDIA Container Toolkit

Este paso ya fue descrito previamente en el [Anexo C: Guía de Instalación y Configuración del NVIDIA Container Toolkit](#anexo-c-guía-de-instalación-y-configuración-del-nvidia-container-toolkit).

### D.5 Configuración del runtime

En la guía de referencia se realiza la configuración del runtime para Docker (tal y como se describió en el Anexo [C.3 Configuración del runtime de contenedores](#c3-configuración-del-runtime-de-contenedores)):

        sudo nvidia-ctk runtime configure --runtime=docker

No obstante, K3s utiliza _containerd_ como runtime interno y no Docker. Por tanto, desde un punto de vista técnico, la configuración más alineada con el runtime real del clúster sería:

        sudo nvidia-ctk runtime configure --runtime=containerd

En el entorno experimental descrito, la integración con Kubernetes resultó funcional tras el despliegue del GPU Operator, sin que fuera necesaria una configuración manual adicional del runtime para containerd. No obstante, no se ha realizado una validación comparativa explícita entre ambas configuraciones.

### D.6 Despliegue del GPU Operator (incluye el NVIDIA Device Plugin)

El GPU Operator se distribuye como chart Helm:

        curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash

Posteriormente, se añade el repositorio del GPU Operator:

        helm repo add nvidia https://nvidia.github.io/gpu-operator
        helm repo update

A continuación, el GPU Operator facilitará la instalación del Device Plugin:

        helm install --wait gpu-operator nvidia/gpu-operator

El parámetro `–wait` garantiza que todos los recursos estén en estado `Ready` antes de continuar.

### D.7 Verificación del recurso GPU en Kubernetes

Finalmente se verifica que el recurso extendido ha sido registrado:

        kubectl get nodes
        kubectl describe node <nombre-del-nodo> | grep -i nvidia

Si la integración es correcta, debe aparecer:

        Capacity:
          nvidia.com/gpu: 1

Esto confirma que el scheduler puede asignar la GPU a los pods que la soliciten.

#### D.7.1 Consideración sobre nodos con GPU

Dado que en el entorno experimental únicamente un nodo dispone de acceso a la GPU física, el NVIDIA Device Plugin (desplegado como DaemonSet por el GPU Operator) se ejecuta exclusivamente en dicho nodo.

En consecuencia, cualquier pod que solicite el recurso `nvidia.com/gpu` será programado automáticamente sobre ese nodo.

## Anexo E: Guía de Configuración de Time-Slicing en Kubernetes

### E.1 Creación de la configuración de time-slicing

Se define un _ConfigMap_ que indica al Device Plugin cuántas réplicas lógicas se desean exponer por cada GPU física (tal y como se indica en la **Figura 14**):

        apiVersion: v1
        kind: ConfigMap
        metadata:
          name: time-slicing-config-map
        data:
          any: |-
            version: v1
            flags:
              migStrategy: none
            sharing:
              timeSlicing:
                resources:
                - name: nvidia.com/gpu
                  replicas: 2

<div align="center">

<img src="images/6k8s/5.png" />

_Figura 14: Creación de ConfigMap en el cluster._

</div>

En este ejemplo, una única GPU física será expuesta como si dispusiera de 2 instancias lógicas.

### E.2 Asociación de la configuración al GPU Operator

Para configurar el _Device Plugin_ y asociar el _ConfigMap_ previamente creado al **GPU Operator**, se actualiza el recurso _ClusterPolicy_ mediante el comando mostrado en la **Figura 15**:

        kubectl patch clusterpolicies.nvidia.com/cluster-policy \
        -n gpu-operator --type merge \
        -p '{"spec": {"devicePlugin": {"config": {"name": "time-slicing-config", "default": "any"}}}}'

<div align="center">

<img src="images/6k8s/6.png" />

_Figura 15: Asociación de la configuración al GPU Operator._

</div>

Tras aplicar el parche, el Device Plugin se reinicia automáticamente y vuelve a registrar el recurso extendido.

### E.3 Verificación del nuevo número de GPUs anunciadas

Se comprueba que el nodo anuncia ahora múltiples instancias lógicas:

        kubectl describe node <nombre-del-nodo> | grep nvidia.com/gpu

Si la configuración es correcta, aparecerá:

        Capacity:
          nvidia.com/gpu: 2

Aunque físicamente solo exista una GPU NVIDIA Tesla T4, el scheduler de Kubernetes ahora interpreta que dispone de dos unidades independientes, permitiendo asignar hasta 2 pods concurrentes solicitando 1 GPU cada uno.

Para una validación visual de cómo el scheduler gestiona estas réplicas lógicas y cómo se distribuye la carga de trabajo real, véase el Anexo [G.2.2 Solicitud de recursos GPU en varios Pods](#g22-solicitud-de-recursos-gpu-en-varios-pods).

### E.4 Ejecución concurrente de múltiples pods

A continuación, pueden lanzarse varios pods solicitando el recurso:

        apiVersion: v1
        kind: Pod
        metadata:
          name: gpu-test-1
        spec:
          restartPolicy: Never
          containers:
          - name: cuda
            image: nvidia/cuda:12.6.2-runtime-ubuntu22.04
            command: ["nvidia-smi", "-l", "5"]
            resources:
              limits:
                nvidia.com/gpu: 1

Repitiendo el despliegue con distintos nombres (`gpu-test-2`, `gpu-test-3`, etc.), puede verificarse que todos los pods se programan correctamente sobre el mismo nodo hasta cubrir el número de asociaciones máximo.

### E.5 Observación del comportamiento

Durante la ejecución concurrente:

- El uso de GPU puede observarse con `nvidia-smi`.

- Se aprecia ejecución simultánea de múltiples procesos CUDA.

- El rendimiento individual por pod disminuye respecto al uso exclusivo.

Este comportamiento confirma que no se está realizando particionado hardware (MIG), sino multiplexación temporal sobre el mismo dispositivo físico.

## Anexo F: Guía de Configuración de MPS en Kubernetes

> **Nota sobre la validación experimental:**
> Es importante aclarar que las pruebas preliminares de este trabajo se realizaron utilizando el motor de codificación de vídeo por hardware (**NVENC**). Aquellos tests iniciales fueron de gran utilidad para demostrar que era posible acceder a la GPU desde múltiples contenedores de forma no exclusiva. Sin embargo, el motor NVENC es un bloque funcional independiente del pipeline de cómputo general. Para esta fase del estudio, se ha migrado a una carga de trabajo basada íntegramente en **CUDA** y gestionada mediante **MPS**, con el fin de exprimir al máximo la capacidad de cálculo paralelo.

### F.1 Preparación de dependencias e instalación del Toolkit

En entornos donde el sistema base no cuenta con las herramientas de control, se instaló el toolkit de CUDA 13.1 y se actualizaron las rutas:

        # Descarga e instalación silenciosa del toolkit de CUDA
        sudo wget https://developer.download.nvidia.com/compute/cuda/13.1.1/local_installers/cuda_13.1.1_590.48.01_linux.run
        sudo sh cuda_13.1.1_590.48.01_linux.run --toolkit --silent --override

        # Configuración de rutas
        export PATH=/usr/local/cuda-13.1/bin:$PATH
        export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}

La instalación del toolkit de CUDA tarda unos minutos en finalizar.

### F.2 Configuración del Servidor MPS

Se prepararon los directorios de comunicación y se arrancó el servidor de control siguiendo los procedimientos de la documentación oficial \[8\]:

        # Preparación de directorios para el socket y logs
        export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
        export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps
        mkdir -p /tmp/nvidia-mps

        # Arranque del demonio de control y del servidor
        nvidia-cuda-mps-control -d
        echo "start_server -uid $UID" | nvidia-cuda-mps-control

        # Verificación
        echo "get_server_list" | sudo nvidia-cuda-mps-control
        ps -ef | grep mps

### F.3 Desarrollo de la carga de trabajo y empaquetado

El kernel (`workload.cu`) realiza operaciones de punto flotante en un bucle masivo:

        #include <iostream>
        #include <cuda_runtime.h>
        #include <unistd.h>

        __global__ void mps_light_kernel(int iterations) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            float val = (float)idx;
            for (int i = 0; i < iterations; ++i) {
                val = fmaf(sinf(val), cosf(val), 0.001f);
            }
        }

        int main() {
            int blocks = 4;
            int threads = 128;
            int iterations = 2000000;

            mps_light_kernel<<<blocks, threads>>>(iterations);

            cudaDeviceSynchronize();
            return 0;
        }

Se utilizó un `Dockerfile` basado en `nvidia/cuda:13.1.1-devel-ubuntu22.04` para compilar el binario y asegurar la compatibilidad:

        FROM nvidia/cuda:13.1.1-devel-ubuntu22.04
        RUN apt update && apt install -y build-essential
        COPY workload.cu /workload.cu
        RUN nvcc workload.cu -O2 -o workload
        CMD ["./workload"]

Posteriormente se construye la imagen a partir de esta configuración:

        docker build --no-cache -t cuda-workload:latest .

### F.4 Ejecución concurrente y validación de resultados

La prueba consiste en lanzar 15 réplicas simultáneas mapeando el socket y activando el IPC del host:

        # Ejecución de 15 contenedores en paralelo con configuración MPS
        time seq 15 | xargs -I{} -P 15 docker run --rm \
          --gpus all \
          --ipc=host \
          -e CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps \
          -e CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps \
          -v /tmp/nvidia-mps:/tmp/nvidia-mps \
          cuda-workload

### F.5 Finalización del servicio y limpieza

Una vez completadas las pruebas, es necesario detener de forma ordenada el demonio de control y los servidores MPS asociados para liberar los recursos del sistema y cerrar los sockets de comunicación:

        # Cierre ordenado del servidor y del demonio de control
        echo quit | sudo nvidia-cuda-mps-control

Este comando asegura que el entorno vuelva a su estado original, permitiendo que futuras aplicaciones accedan a la GPU de forma exclusiva si fuera necesario, sin la intermediación de la capa MPS.

## Anexo G: Casos de uso con capturas

En esta sección se presentan distintos escenarios prácticos de ejecución, tanto en Docker como en Kubernetes, con el objetivo de comparar los modelos de acceso, planificación y compartición de GPU.

Se incluyen capturas de configuración y evidencias de carga real sobre la GPU, permitiendo validar experimentalmente el comportamiento descrito.

> **Nota sobre las capturas de configuración:**
> Estas capturas se incluyen únicamente en los primeros escenarios a fin de documentar el procedimiento. En los casos posteriores se presentan exclusivamente los resultados experimentales, evitando la repetición de pasos ya descritos.

> **Nota sobre la ejecución de carga real:**
> En este contexto, se ha decidido probar la carga real con la herramienta **ffmpeg** y los comandos para ejecutar los procesos son los siguientes:
>
> ```bash
> apt update && apt install -y ffmpeg
> ffmpeg -f lavfi -i testsrc=duration=60:size=1920x1080:rate=60 \
> -c:v h264_nvenc -preset p1 out_big.mp4
> ```
>
> En caso de necesitar una ejecución más demandante, se optará por la siguiente configuración:
>
> ```bash
> ffmpeg -f lavfi -i testsrc=duration=1200:size=3840x2160:rate=120  \
> -c:v h264_nvenc -preset p7 -b:v 50M out_4k.mp4
> ```

### G.1 Escenarios en Docker

#### G.1.1 Ejecución simple con GPU

Se evalúa el acceso exclusivo a la GPU desde un único contenedor Docker. A continuación, se muestran tanto los pasos de configuración (**Figuras 16 y 17**) como la ejecución de una carga real sobre el dispositivo (**Figura 18**), verificando la correcta integración del NVIDIA Container Toolkit y la visibilidad de la GPU mediante `nvidia-smi`.

<div align="center">

<img src="images/1docker/1.1.png" />

_Figura 16: Ejecución de comando nvidia-smi en el host._

</div>
<div align="center">

<img src="images/1docker/1.2.png" />

_Figura 17: Ejecución de contenedor con GPU asignada._

</div>
<div align="center">

<img src="images/1docker/2.png" />

_Figura 18: Ejecución de carga real en el contenedor (izquierda) y monitorización simultánea en el host mediante nvidia-smi (derecha)._

</div>

#### G.1.2 Múltiples contenedores compartiendo GPU

Se analiza el comportamiento de la GPU cuando varios contenedores Docker se ejecutan de forma concurrente. Las capturas permiten observar la configuración inicial (**Figura 19**) y la ejecución simultánea de cargas reales (**Figura 20**), evidenciando el reparto de recursos y la posible contención.

<div align="center">

<img src="images/2dockers/compatibility.png" />

_Figura 19: Ejecución de contenedor con GPU asignada._

</div>
<div align="center">

<img src="images/2dockers/test.png" />

_Figura 20: Ejecución de carga real en el contenedor (izquierda) y monitorización simultánea en el host mediante nvidia-smi (derecha)._

</div>

En este caso, podemos confirmar que se usa la misma GPU por el identificador del PCI físico **00000000:00:05.0**.

### G.2 Escenarios en Kubernetes

#### G.2.1 Solicitud de recursos GPU en un solo Pod

Se examina la ejecución de un pod con acceso a GPU.

Puesto que se ha indicado cómo crear un pod con GPU en el [Anexo E: Guía de Configuración de Time-Slicing en Kubernetes](#anexo-e-guía-de-configuración-de-time-slicing-en-kubernetes), solo queda mostrar el resultado del test de carga de trabajo (**Figura 21**):

<div align="center">

<img src="images/3k8/5.png" />

_Figura 21: Ejecución de carga real en el pod (izquierda) y monitorización simultánea en el host mediante nvidia-smi (derecha)._

</div>

Adicionalmente, se detalla el archivo YAML:

        apiVersion: v1
        kind: Pod
        metadata:
          name: ubuntu-gpu-shell
        spec:
          restartPolicy: Never
          containers:
            - name: ubuntu
              image: nvidia/cuda:12.3.1-base-ubuntu22.04
              command: ["sleep", "infinity"]
              resources:
                limits:
                  nvidia.com/gpu: 1

#### G.2.2 Solicitud de recursos GPU en varios Pods

En el caso de requerir la ejecución concurrente de varios pods en un mismo clúster, resulta necesario habilitar el mecanismo de Time-Slicing (véase el [Anexo E: Guía de Configuración de Time-Slicing en Kubernetes](#anexo-e-guía-de-configuración-de-time-slicing-en-kubernetes)).

A continuación, se presentan exclusivamente los resultados del test de carga de trabajo (**Figura 22**), omitiéndose los pasos de configuración ya descritos previamente.

<div align="center">

<img src="images/6k8s/9.png" />

_Figura 22: Ejecución de carga real en los pods (izquierda y centro) y monitorización simultánea en el host mediante nvidia-smi (derecha)._

</div>

### G.3: Escenarios combinados Docker y Kubernetes

#### G.3.1 Un contenedor con un pod

Se examina la ejecución de un pod y un contenedor con acceso a GPU.

A continuación, se presentan exclusivamente los resultados del test de carga de trabajo (**Figura 23**), omitiéndose los pasos de configuración ya descritos previamente.

<div align="center">

<img src="images/4docker-k8/2.png" />

_Figura 23: Ejecución de carga real en el pod (izquierda), en el contenedor (centro) y monitorización simultánea en el host mediante nvidia-smi (derecha)._

</div>

#### G.3.2 Varios contenedores con un pod

Tal y como se muestra en el caso anterior, podremos añadir más contenedores a este diseño sin requerir de configuración adicional.

A continuación, se presentan exclusivamente los resultados del test de carga de trabajo (**Figura 24**), omitiéndose los pasos de configuración ya descritos previamente.

<div align="center">

<img src="images/5dockers-k8/2.png" />

_Figura 24: Ejecución de carga real en el pod (terminal 1), en los contenedores (terminales 2 y 3) y monitorización simultánea en el host mediante nvidia-smi (terminal 4)._

</div>

#### G.3.3 Varios contenedores con varios pods

Se estudia un escenario combinado donde múltiples pods y múltiples contenedores compiten por el uso de la misma GPU.

De nuevo, si se requiere de la ejecución concurrente de varios pods en un mismo clúster, resulta necesario habilitar el mecanismo de Time-Slicing (véase el [Anexo E: Guía de Configuración de Time-Slicing en Kubernetes](#anexo-e-guía-de-configuración-de-time-slicing-en-kubernetes)).

A continuación, se presentan exclusivamente los resultados del test de carga de trabajo (**Figura 25**), omitiéndose los pasos de configuración ya descritos previamente.

<div align="center">

<img src="images/7dockers-k8s/2.png" />

_Figura 25: Ejecución de carga real en los contenedores (terminales 1 y 2), en los pods (terminales 3 y 4) y monitorización simultánea en el host mediante nvidia-smi (terminal 5)._

</div>
````

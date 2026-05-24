def procesar_vector_predicciones(predicciones_crudas, fps, window_size=5, min_vuelo_ms=200, min_contacto_ms=100):

    n = len(predicciones_crudas)
    predicciones_filtradas = [0] * n
    half_window = window_size // 2
    
    for i in range(n):
        start = max(0, i - half_window)
        end = min(n, i + half_window + 1)
        ventana = predicciones_crudas[start:end]
        predicciones_filtradas[i] = 1 if sum(ventana) > len(ventana) / 2 else 0

    saltos_detectados = []
    en_vuelo = False
    start_idx = 0
    
    for i in range(n):
        if predicciones_filtradas[i] == 1 and not en_vuelo:
            en_vuelo = True
            start_idx = i
        elif predicciones_filtradas[i] == 0 and en_vuelo:
            en_vuelo = False
            end_idx = i - 1
            saltos_detectados.append({'start': start_idx, 'end': end_idx})
            
    if en_vuelo:
        saltos_detectados.append({'start': start_idx, 'end': n - 1})
        
    predicciones_limpias = list(predicciones_filtradas)
    saltos_finales = []
    
    for salto in saltos_detectados:
        frames_vuelo = salto['end'] - salto['start'] + 1
        tiempo_vuelo_s = frames_vuelo / fps
        tiempo_vuelo_ms = tiempo_vuelo_s * 1000
        
        if tiempo_vuelo_ms >= min_vuelo_ms:
            # Es un salto válido
            altura_cm = 122.625 * (tiempo_vuelo_s ** 2)
            saltos_finales.append({
                'frame_despegue': salto['start'],
                'frame_aterrizaje': salto['end'],
                'tiempo_vuelo_s': tiempo_vuelo_s,
                'altura_cm': altura_cm
            })
        else:
            # Falso positivo, revertir a Contacto
            for j in range(salto['start'], salto['end'] + 1):
                predicciones_limpias[j] = 0

    return predicciones_limpias, saltos_finales

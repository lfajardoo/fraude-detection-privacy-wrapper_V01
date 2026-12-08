"""
Tests unitarios para privacy-api
Valida que privacy_layer y client funcionan correctamente
"""

import inspect
import unittest
import warnings
from unittest.mock import patch, MagicMock
from requests.exceptions import ConnectionError as RequestsConnectionError
from privacy_layer import DifferentialPrivacyLayer
from client import ModelAPIClient
import config
from config import EPSILON_FRAUD_PROBABILITY, EPSILON_CONFIDENCE_SCORE
from governor import (
    GovernanceDecision, governor,
    validate_monotone_schedule, epsilon_from_risk, MONOTONE_EPSILON_SCHEDULE,
)
from output_epsilon_selector import select_epsilon_in, select_epsilon_out
from metrics.noise_metrics import mae, rmse, noise_summary
from metrics.classification_metrics import (
    confusion_matrix_counts, accuracy, fnr, f1,
    informedness, markedness, mcc, classification_report,
)
from metrics.privacy_metrics import (
    utility_retention, risk_noise_correlation, privacy_utility_summary,
)

try:
    from fastapi.testclient import TestClient as _TestClient
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False


class TestOutputEpsilonSelector(unittest.TestCase):
    """Pruebas de regresión del selector de epsilon_out."""

    def test_analista_role_returns_table_value(self):
        """El rol analista retorna el ε de la tabla (0.5)."""
        self.assertEqual(select_epsilon_out("analista"), 0.5)

    def test_supervisor_role_returns_table_value(self):
        """El rol supervisor retorna el ε de la tabla (2.0)."""
        self.assertEqual(select_epsilon_out("supervisor"), 2.0)

    def test_none_role_uses_default(self):
        """Sin rol (None) usa ROL_DEFAULT (analista, el más protegido)."""
        self.assertEqual(select_epsilon_out(None), 0.5)
        self.assertEqual(select_epsilon_out(), 0.5)

    def test_invalid_role_raises_value_error(self):
        """Rol inválido levanta ValueError (traducido a HTTP 422)."""
        with self.assertRaises(ValueError):
            select_epsilon_out("unknown_role")
        with self.assertRaises(ValueError):
            select_epsilon_out("")

    def test_selector_ignores_data_signature(self):
        """La firma no debe aceptar p/conf/is_fraud ni features (independencia dato→ε)."""
        import inspect
        params = set(inspect.signature(select_epsilon_out).parameters)
        forbidden = {"p", "fraud_probability", "conf", "confidence_score",
                     "is_fraud", "Amount", "Time", "V1", "V4"}
        self.assertFalse(forbidden & params, f"Parámetros prohibidos: {forbidden & params}")


class TestInputEpsilonSelector(unittest.TestCase):
    """Pruebas del selector de ε_in por rol (simétrico a select_epsilon_out)."""

    def test_roles_return_table_values(self):
        self.assertEqual(select_epsilon_in("analista"), 1.0)
        self.assertEqual(select_epsilon_in("supervisor"), 4.0)

    def test_none_role_uses_default(self):
        """Sin rol (None) usa ROL_DEFAULT."""
        esperado = config.ROL_EPSILON_IN[config.ROL_DEFAULT]
        self.assertEqual(select_epsilon_in(None), esperado)
        self.assertEqual(select_epsilon_in(), esperado)

    def test_invalid_role_raises_value_error_with_output_selector_format(self):
        for rol in ("unknown_role", ""):
            with self.assertRaises(ValueError) as en_in:
                select_epsilon_in(rol)
            with self.assertRaises(ValueError) as en_out:
                select_epsilon_out(rol)
            self.assertEqual(str(en_in.exception), str(en_out.exception))

    def test_selector_ignores_data_signature(self):
        """La firma no debe aceptar p/conf/is_fraud ni features (independencia dato→ε)."""
        params = set(inspect.signature(select_epsilon_in).parameters)
        forbidden = {"p", "fraud_probability", "conf", "confidence_score",
                     "is_fraud", "Amount", "Time", "V1", "V4"}
        self.assertFalse(forbidden & params, f"Parámetros prohibidos: {forbidden & params}")
        self.assertEqual(params, {"rol"})


class TestRoleEpsilonConfig(unittest.TestCase):
    """validate_role_epsilons: coherencia de las tablas de ε por rol."""

    def test_current_values_do_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            config.validate_role_epsilons()
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_eps_in_above_n_salidas_times_eps_out_warns(self):
        """ε_in > N_SALIDAS·ε_out: ε_in no tendría efecto en min(ε_in, N_SALIDAS·ε_out)."""
        eps_out = 1.0
        eps_in = config.N_SALIDAS * eps_out + 0.5
        with patch.dict(config.ROL_EPSILON_IN, {"temporal": eps_in}), \
             patch.dict(config.ROL_EPSILON_OUT, {"temporal": eps_out}):
            with self.assertWarns(UserWarning) as ctx:
                config.validate_role_epsilons()
        self.assertIn("temporal", str(ctx.warning))

    def test_role_missing_in_one_table_raises(self):
        with patch.dict(config.ROL_EPSILON_IN, {"solo_in": 1.0}):
            with self.assertRaises(ValueError):
                config.validate_role_epsilons()
        with patch.dict(config.ROL_EPSILON_OUT, {"solo_out": 1.0}):
            with self.assertRaises(ValueError):
                config.validate_role_epsilons()

    def test_default_role_must_be_in_tables(self):
        with patch.object(config, "ROL_DEFAULT", "inexistente"):
            with self.assertRaises(ValueError):
                config.validate_role_epsilons()



class TestPrivacyLayer(unittest.TestCase):
    """Tests para DifferentialPrivacyLayer"""

    def setUp(self):
        """Inicializar antes de cada test"""
        self.dp_laplace = DifferentialPrivacyLayer(mechanism="laplace")
        self.dp_gaussian = DifferentialPrivacyLayer(mechanism="gaussian")

    def test_laplace_initialization(self):
        """Test: Inicialización con Laplace"""
        self.assertEqual(self.dp_laplace.mechanism, "laplace")

    def test_gaussian_initialization(self):
        """Test: Inicialización con Gaussian"""
        self.assertEqual(self.dp_gaussian.mechanism, "gaussian")

    def test_invalid_mechanism(self):
        """Test: Rechazo de mecanismo inválido"""
        with self.assertRaises(ValueError):
            DifferentialPrivacyLayer(mechanism="invalid")

    def test_probability_clipping(self):
        """Test: Valores de probabilidad están en [0, 1]"""
        for _ in range(10):  # Múltiples iteraciones por aleatoriedad
            result = self.dp_laplace.apply_dp_to_probability(0.5)
            self.assertGreaterEqual(result, 0.0)
            self.assertLessEqual(result, 1.0)

    def test_confidence_clipping(self):
        """Test: Valores de confianza están en [0, 1]"""
        for _ in range(10):
            result = self.dp_laplace.apply_dp_to_confidence(0.7)
            self.assertGreaterEqual(result, 0.0)
            self.assertLessEqual(result, 1.0)

    def test_response_transformation(self):
        """Test: Transformación de respuesta completa"""
        response = {
            "is_fraud": 0,
            "fraud_probability": 0.2,
            "confidence_score": 0.95,
            "message": "Test"
        }
        result = self.dp_laplace.apply_dp_to_response(response.copy())

        # Verificar que fue modificado
        self.assertIn("fraud_probability", result)
        self.assertIn("confidence_score", result)

        # Verificar bounds
        self.assertGreaterEqual(result["fraud_probability"], 0.0)
        self.assertLessEqual(result["fraud_probability"], 1.0)
        self.assertGreaterEqual(result["confidence_score"], 0.0)
        self.assertLessEqual(result["confidence_score"], 1.0)

    def test_output_shield_uses_epsilon_out_for_both_fields(self):
        """Regresión del cruce de ε: fraud_probability y confidence_score usan ε_out,
        NUNCA epsilon_in (que pertenece al input shield)."""
        captured = {}
        real_apply = DifferentialPrivacyLayer._apply_dp
        def spy(self, value, lower_bound, upper_bound, epsilon, delta=1e-6,
                label="value", mechanism=None):
            if label in ("fraud_probability", "confidence_score"):
                captured[label] = epsilon
            return real_apply(self, value, lower_bound, upper_bound, epsilon,
                              delta=delta, label=label, mechanism=mechanism)
        # epsilon_in deliberadamente distinto de epsilon_out para detectar el cruce
        decision = GovernanceDecision(
            mechanism="laplace", epsilon=1.0, delta=1e-6, budget_allowed=True,
            epsilon_in=7.0, epsilon_out=0.5,
        )
        with patch.object(DifferentialPrivacyLayer, "_apply_dp", spy):
            self.dp_laplace.apply_dp_to_response(
                {"is_fraud": 1, "fraud_probability": 0.8, "confidence_score": 0.9},
                decision=decision,
            )
        self.assertEqual(captured["fraud_probability"], 0.5)   # ε_out, no 7.0
        self.assertEqual(captured["confidence_score"], 0.5)

    def test_output_shield_falls_back_to_epsilon_when_no_epsilon_out(self):
        """Sin epsilon_out (p. ej. legacy), ambos campos usan decision.epsilon."""
        captured = {}
        real_apply = DifferentialPrivacyLayer._apply_dp
        def spy(self, value, lower_bound, upper_bound, epsilon, delta=1e-6,
                label="value", mechanism=None):
            if label in ("fraud_probability", "confidence_score"):
                captured[label] = epsilon
            return real_apply(self, value, lower_bound, upper_bound, epsilon,
                              delta=delta, label=label, mechanism=mechanism)
        decision = GovernanceDecision(
            mechanism="laplace", epsilon=1.0, delta=1e-6, budget_allowed=True,
        )
        with patch.object(DifferentialPrivacyLayer, "_apply_dp", spy):
            self.dp_laplace.apply_dp_to_response(
                {"is_fraud": 1, "fraud_probability": 0.8, "confidence_score": 0.9},
                decision=decision,
            )
        self.assertEqual(captured["fraud_probability"], 1.0)
        self.assertEqual(captured["confidence_score"], 1.0)

    def test_get_info(self):
        """Test: Obtener información de configuración"""
        info = self.dp_laplace.get_info()

        self.assertIn("mechanism", info)
        self.assertIn("epsilon_fraud_probability", info)
        self.assertIn("epsilon_confidence_score", info)
        self.assertIn("delta", info)
        self.assertEqual(info["mechanism"], "laplace")


class TestModelAPIClient(unittest.TestCase):
    """Tests para ModelAPIClient"""

    def setUp(self):
        """Inicializar antes de cada test"""
        self.client = ModelAPIClient()

    @patch('client.requests.post')
    def test_predict_success(self, mock_post):
        """Test: Predicción exitosa"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "is_fraud": 0,
            "fraud_probability": 0.1,
            "confidence_score": 0.95,
            "message": "Legítimo"
        }
        mock_post.return_value = mock_response

        transaction = {"Time": 0, "V1": -1.35, "V2": -0.07}
        result = self.client.predict(transaction)

        self.assertEqual(result["is_fraud"], 0)
        self.assertEqual(result["fraud_probability"], 0.1)
        mock_post.assert_called_once()

    @patch('client.requests.post')
    def test_predict_connection_error(self, mock_post):
        """Test: Manejo de error de conexión"""
        mock_post.side_effect = RequestsConnectionError("Connection refused")

        transaction = {"Time": 0, "V1": -1.35}
        with self.assertRaises(ConnectionError):
            self.client.predict(transaction)

    @patch('client.requests.get')
    def test_health_check_success(self, mock_get):
        """Test: Health check exitoso"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "healthy",
            "model_loaded": True
        }
        mock_get.return_value = mock_response

        result = self.client.health()
        self.assertTrue(result)

    @patch('client.requests.get')
    def test_health_check_failure(self, mock_get):
        """Test: Health check fallido"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "unhealthy",
            "model_loaded": False
        }
        mock_get.return_value = mock_response

        result = self.client.health()
        self.assertFalse(result)

    @patch('client.requests.get')
    def test_get_features(self, mock_get):
        """Test: Obtener features"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "features": ["Time", "V1", "V2", "Amount"],
            "total": 4
        }
        mock_get.return_value = mock_response

        result = self.client.get_features()
        self.assertEqual(result["total"], 4)


class TestIntegration(unittest.TestCase):
    """Tests de integración (sin mocks)"""

    def test_privacy_layer_deterministic_bounds(self):
        """Test: DP siempre respeta bounds"""
        dp = DifferentialPrivacyLayer()

        for value in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
            result = dp.apply_dp_to_probability(value)
            self.assertGreaterEqual(result, 0.0, f"Fallo para valor {value}")
            self.assertLessEqual(result, 1.0, f"Fallo para valor {value}")

    def test_mechanism_switching(self):
        """Test: Cambiar mecanismo dinámicamente"""
        dp = DifferentialPrivacyLayer(mechanism="laplace")
        self.assertEqual(dp.mechanism, "laplace")

        # Cambiar a gaussian
        dp.mechanism = "gaussian"
        dp._validate_mechanism()
        self.assertEqual(dp.mechanism, "gaussian")


# ===========================================================================
# Tests de métricas de ruido [Chai & Draxler, 2014]
# ===========================================================================

class TestNoiseMetrics(unittest.TestCase):
    """Tests para metrics/noise_metrics.py"""

    def test_mae_perfect(self):
        pairs = [(0.5, 0.5), (0.8, 0.8)]
        self.assertAlmostEqual(mae(pairs), 0.0)

    def test_rmse_perfect(self):
        pairs = [(0.5, 0.5), (0.8, 0.8)]
        self.assertAlmostEqual(rmse(pairs), 0.0)

    def test_mae_known_value(self):
        # |0.9-0.7| + |0.3-0.1| = 0.2 + 0.2 → mean = 0.2
        pairs = [(0.9, 0.7), (0.3, 0.1)]
        self.assertAlmostEqual(mae(pairs), 0.2)

    def test_rmse_known_value(self):
        # sqrt((0.2^2 + 0.2^2) / 2) = 0.2
        pairs = [(0.9, 0.7), (0.3, 0.1)]
        self.assertAlmostEqual(rmse(pairs), 0.2)

    def test_rmse_ge_mae(self):
        """RMSE ≥ MAE always [Chai & Draxler §2]."""
        pairs = [(0.9, 0.5), (0.4, 0.45), (0.1, 0.6)]
        self.assertGreaterEqual(rmse(pairs), mae(pairs))

    def test_empty_pairs(self):
        self.assertEqual(mae([]), 0.0)
        self.assertEqual(rmse([]), 0.0)

    def test_noise_summary_keys(self):
        report = noise_summary([(0.8, 0.6), (0.3, 0.2)])
        for key in ("mae", "rmse", "rmse_mae_ratio", "noise_std", "n_samples"):
            self.assertIn(key, report)

    def test_noise_summary_ratio_none_when_mae_zero(self):
        report = noise_summary([(0.5, 0.5)])
        self.assertIsNone(report["rmse_mae_ratio"])

    def test_noise_summary_ratio_none_with_single_sample(self):
        """ratio must be None with n<2 — equals 1.0 trivially with 1 sample."""
        report = noise_summary([(0.8, 0.6)])
        self.assertIsNone(report["rmse_mae_ratio"])

    def test_noise_std_none_with_single_sample(self):
        report = noise_summary([(0.8, 0.6)])
        self.assertIsNone(report["noise_std"])

    def test_noise_std_computed_with_multiple_samples(self):
        pairs = [(0.8, 0.6), (0.5, 0.45), (0.9, 0.7)]
        report = noise_summary(pairs)
        self.assertIsNotNone(report["noise_std"])
        self.assertGreaterEqual(report["noise_std"], 0.0)

    def test_noise_std_zero_for_equal_noise(self):
        """Constant noise magnitude across repetitions → std = 0."""
        pairs = [(0.8, 0.6), (0.5, 0.3), (0.9, 0.7)]  # |noise| = 0.2 always
        report = noise_summary(pairs)
        self.assertAlmostEqual(report["noise_std"], 0.0)


# ===========================================================================
# Tests de métricas de clasificación [Powers, 2011; Fawcett, 2006]
# ===========================================================================

class TestClassificationMetrics(unittest.TestCase):
    """Tests para metrics/classification_metrics.py"""

    def setUp(self):
        # 4 TP, 1 FP, 3 TN, 2 FN
        self.y_true = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
        self.y_pred = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

    def test_confusion_matrix(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        self.assertEqual(cm["tp"], 4)
        self.assertEqual(cm["fp"], 1)
        self.assertEqual(cm["tn"], 3)
        self.assertEqual(cm["fn"], 2)

    def test_accuracy(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        self.assertAlmostEqual(accuracy(cm), 0.7)  # (4+3)/10

    def test_fnr(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        # FN=2, TP=4 → FNR = 2/6 ≈ 0.333
        self.assertAlmostEqual(fnr(cm), 2 / 6)

    def test_f1(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        # 2*4 / (2*4 + 1 + 2) = 8/11
        self.assertAlmostEqual(f1(cm), 8 / 11)

    def test_informedness_range(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        val = informedness(cm)
        self.assertGreaterEqual(val, -1.0)
        self.assertLessEqual(val, 1.0)

    def test_markedness_range(self):
        cm = confusion_matrix_counts(self.y_true, self.y_pred)
        val = markedness(cm)
        self.assertGreaterEqual(val, -1.0)
        self.assertLessEqual(val, 1.0)

    def test_mcc_perfect_classifier(self):
        """MCC = 1 for perfect predictions."""
        y = [1, 0, 1, 0]
        cm = confusion_matrix_counts(y, y)
        inf_val = informedness(cm)
        mark_val = markedness(cm)
        self.assertAlmostEqual(mcc(inf_val, mark_val), 1.0)

    def test_classification_report_keys(self):
        report = classification_report(self.y_true, self.y_pred)
        for key in ("confusion_matrix", "accuracy", "fnr", "f1",
                    "informedness", "markedness", "mcc", "n_samples"):
            self.assertIn(key, report)

    def test_empty_predictions_zero_denominator(self):
        """All-zero predictions should not raise."""
        y_true = [1, 1, 1]
        y_pred = [0, 0, 0]
        report = classification_report(y_true, y_pred)
        self.assertEqual(report["fnr"], 1.0)
        self.assertEqual(report["f1"], 0.0)


# ===========================================================================
# Tests de métricas de privacidad-utilidad [Geng et al., 2020]
# ===========================================================================

class TestPrivacyMetrics(unittest.TestCase):
    """Tests para metrics/privacy_metrics.py"""

    def test_utility_retention_perfect(self):
        self.assertAlmostEqual(utility_retention(0.9, 0.9), 1.0)

    def test_utility_retention_degraded(self):
        self.assertAlmostEqual(utility_retention(0.9, 0.45), 0.5)

    def test_utility_retention_zero_original(self):
        self.assertAlmostEqual(utility_retention(0.0, 0.0), 1.0)
        self.assertAlmostEqual(utility_retention(0.0, 0.5), 0.0)

    def test_risk_noise_correlation_uncorrelated(self):
        # All-same noise → zero correlation
        pairs = [(0.1, 0.1), (0.5, 0.1), (0.9, 0.1)]
        corr = risk_noise_correlation(pairs)
        self.assertAlmostEqual(corr, 0.0)

    def test_risk_noise_correlation_positive(self):
        # Noise increases with risk → positive correlation
        pairs = [(0.1, 0.01), (0.5, 0.05), (0.9, 0.09)]
        corr = risk_noise_correlation(pairs)
        self.assertGreater(corr, 0.9)

    def test_risk_noise_correlation_insufficient_data(self):
        self.assertAlmostEqual(risk_noise_correlation([]), 0.0)
        self.assertAlmostEqual(risk_noise_correlation([(0.5, 0.1)]), 0.0)

    def test_privacy_utility_summary_keys(self):
        summary = privacy_utility_summary(0.92, 0.85, [(0.8, 0.05), (0.3, 0.04)])
        for key in ("utility_original", "utility_with_dp", "utility_retention",
                    "risk_noise_correlation", "n_samples"):
            self.assertIn(key, summary)


# ===========================================================================
# Tests de monotonía del governor [Kotłowski & Słowiński, 2013]
# ===========================================================================

class TestGovernorMonotonicity(unittest.TestCase):
    """Tests para las funciones de monotonía en governor.py"""

    def test_canonical_schedule_is_monotone(self):
        """MONOTONE_EPSILON_SCHEDULE debe ser estrictamente decreciente."""
        self.assertTrue(validate_monotone_schedule(MONOTONE_EPSILON_SCHEDULE))

    def test_violation_raises(self):
        # high_risk listed first with higher epsilon than very_high_risk → violation
        bad_schedule = {"very_high_risk": 5.0, "high_risk": 1.0}
        with self.assertRaises(ValueError):
            validate_monotone_schedule(bad_schedule)

    def test_epsilon_from_risk_decreasing(self):
        """epsilon_from_risk must be non-increasing as risk increases."""
        risks = [0.05, 0.25, 0.45, 0.65, 0.85]
        epsilons = [epsilon_from_risk(r) for r in risks]
        for i in range(1, len(epsilons)):
            self.assertLessEqual(
                epsilons[i], epsilons[i - 1],
                f"Monotonicity broken at risk={risks[i]}: "
                f"epsilon={epsilons[i]} > previous={epsilons[i-1]}"
            )

    def test_epsilon_from_risk_boundaries(self):
        self.assertEqual(epsilon_from_risk(0.0), MONOTONE_EPSILON_SCHEDULE["very_low_risk"])
        self.assertEqual(epsilon_from_risk(1.0), MONOTONE_EPSILON_SCHEDULE["very_high_risk"])


# ===========================================================================
# Tests del nuevo schema de /predict
# ===========================================================================

@unittest.skipUnless(_HAS_FASTAPI, "fastapi not installed")
class TestPredictSchema(unittest.TestCase):
    """Tests del nuevo schema de respuesta del endpoint /predict."""

    _MODEL_RESPONSE = {
        "is_fraud": 1,
        "fraud_probability": 0.85,
        "confidence_score": 0.90,
        "message": "FRAUDE DETECTADO",
    }

    _PAYLOAD = {
        "Time": 0.0, "V1": -1.35, "V2": -0.07, "V3": 2.53,
        "V4": 1.38, "V5": -0.33, "V6": 0.46, "V7": 0.24,
        "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55,
        "V12": -0.62, "V13": -0.99, "V14": -0.31, "Amount": 149.62,
    }

    def setUp(self):
        from fastapi.testclient import TestClient
        from app import app
        self.client = TestClient(app)
    @patch("app.model_client.predict")
    def _post_predict(self, mock_predict, mode="governed", compare_modes=False):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        url = f"/predict?mode={mode}&compare_modes={str(compare_modes).lower()}"
        resp = self.client.post(url, json=dict(self._PAYLOAD))
        self.assertEqual(resp.status_code, 200)
        return resp.json()

    @patch("app.model_client.predict")
    def test_top_level_keys_present(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        for key in ("request_context", "ground_truth", "input_shield",
                    "output_shield", "privacy_accounting"):
            self.assertIn(key, data, f"Missing top-level key: {key}")
        self.assertNotIn("output_shield_metrics", data)

    @patch("app.model_client.predict")
    def test_mode_comparison_absent_by_default(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        self.assertNotIn("mode_comparison", data)

    @patch("app.model_client.predict")
    def test_mode_comparison_present_when_requested(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict(compare_modes=True)
        self.assertIn("mode_comparison", data)
        self.assertIn("legacy", data["mode_comparison"])
        self.assertIn("governed", data["mode_comparison"])
        self.assertIsInstance(data["mode_comparison"]["legacy"], dict)
        self.assertIsInstance(data["mode_comparison"]["governed"], dict)

    @patch("app.model_client.predict")
    def test_ground_truth_matches_model_output(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        gt = data["ground_truth"]
        self.assertIn("is_fraud", gt)
        self.assertIn("fraud_probability", gt)
        self.assertIn("confidence_score", gt)
        self.assertEqual(gt["is_fraud"], self._MODEL_RESPONSE["is_fraud"])
        self.assertAlmostEqual(gt["fraud_probability"], self._MODEL_RESPONSE["fraud_probability"])
        self.assertAlmostEqual(gt["confidence_score"], self._MODEL_RESPONSE["confidence_score"])

    @patch("app.model_client.predict")
    def test_output_shield_sample_is_single_object(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        self.assertNotIn("samples", data["output_shield"])
        sample = data["output_shield"]["sample"]
        self.assertIsInstance(sample, dict)
        for k in ("is_fraud", "fraud_probability", "confidence_score", "message"):
            self.assertIn(k, sample)
        self.assertNotIn("index", sample)

    @patch("app.model_client.predict")
    def test_input_shield_noise_resampled_per_request(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        self.assertEqual(data["input_shield"]["noise_resampled_per"], "request")
        self.assertNotIn("noise_resampled_per", data["output_shield"])

    @patch("app.model_client.predict")
    def test_privacy_accounting_new_contract(self, mock_predict):
        """privacy_accounting expone rol/n_sal/epsilon_teorico_consulta; sin policy/review_required/budget_allowed."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        pa = data["privacy_accounting"]
        for key in ("rol", "n_sal", "epsilon_teorico_consulta",
                    "epsilon_in_total", "epsilon_out", "delta"):
            self.assertIn(key, pa, f"Falta clave: {key}")
        for removed in ("policy", "review_required", "budget_allowed", "selector_used"):
            self.assertNotIn(removed, pa, f"Clave obsoleta presente: {removed}")
        self.assertEqual(pa["n_sal"], 2)
        self.assertEqual(
            pa["epsilon_teorico_consulta"],
            min(pa["epsilon_in_total"], 2 * pa["epsilon_out"]),
        )

    @patch("app.model_client.predict")
    def test_noise_repetitions_removed_from_response(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        self.assertNotIn("noise_repetitions", data["request_context"])
        self.assertNotIn("noise_repetitions", data["privacy_accounting"])
        self.assertNotIn("epsilon_out_effective_sequential_basic", data["privacy_accounting"])
        self.assertIn("epsilon_out", data["privacy_accounting"])

    @patch("app.model_client.predict")
    def test_default_role_is_analista(self, mock_predict):
        """Sin rol en el body, privacy_accounting.rol == ROL_DEFAULT (analista)."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict()
        self.assertEqual(data["privacy_accounting"]["rol"], "analista")

    @patch("app.model_client.predict")
    def test_invalid_rol_returns_422(self, mock_predict):
        """Rol inválido en el body → 422."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        payload = {**self._PAYLOAD, "rol": "no_existe"}
        resp = self.client.post("/predict?mode=governed", json=payload)
        self.assertEqual(resp.status_code, 422)

    @patch("app.model_client.predict")
    def test_rol_in_body_drives_epsilon_out(self, mock_predict):
        """El rol del body elige ε_out según ROL_EPSILON_OUT."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        payload = {**self._PAYLOAD, "rol": "supervisor"}
        resp = self.client.post("/predict?mode=governed", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["privacy_accounting"]["rol"], "supervisor")
        self.assertEqual(data["privacy_accounting"]["epsilon_out"], 2.0)

    @patch("app.model_client.predict")
    def test_governed_ignores_epsilon_out_override(self, mock_predict):
        """En governed, el override transaction.epsilon_out se IGNORA (independencia dato→ε)."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        payload = {**self._PAYLOAD, "epsilon_out": 9.9, "rol": "analista"}
        resp = self.client.post("/predict?mode=governed", json=payload)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["privacy_accounting"]["epsilon_out"], 0.5)

    @patch("app.model_client.predict")
    def test_governed_data_independence(self, mock_predict):
        """Dos predicciones con p muy distinta y el mismo rol reciben el mismo ε_out."""
        resp1_payload = {**self._PAYLOAD, "rol": "analista"}
        resp2_payload = {**self._PAYLOAD, "rol": "analista"}
        mock_predict.return_value = {**self._MODEL_RESPONSE, "fraud_probability": 0.01, "is_fraud": 0, "confidence_score": 0.99}
        r1 = self.client.post("/predict?mode=governed", json=resp1_payload).json()
        mock_predict.return_value = {**self._MODEL_RESPONSE, "fraud_probability": 0.99, "is_fraud": 1, "confidence_score": 0.99}
        r2 = self.client.post("/predict?mode=governed", json=resp2_payload).json()
        self.assertEqual(r1["privacy_accounting"]["epsilon_out"],
                         r2["privacy_accounting"]["epsilon_out"])

    @patch("app.model_client.predict")
    def test_governed_scale_matches_rol(self, mock_predict):
        """En governed, el output shield usa scale = 1/ε_out(rol) para p y conf."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        captured = []
        real_apply = DifferentialPrivacyLayer._apply_dp
        def spy(self, value, lower_bound, upper_bound, epsilon, delta=1e-6,
                label="value", mechanism=None):
            if label in ("fraud_probability", "confidence_score"):
                captured.append((label, epsilon))
            return real_apply(self, value, lower_bound, upper_bound, epsilon,
                              delta=delta, label=label, mechanism=mechanism)
        with patch.object(DifferentialPrivacyLayer, "_apply_dp", spy):
            payload = {**self._PAYLOAD, "rol": "supervisor"}
            r = self.client.post("/predict?mode=governed", json=payload)
            self.assertEqual(r.status_code, 200)
        # Dos invocaciones del output shield, ambas con ε = 2.0 (supervisor).
        # scale Laplace = 1/ε = 0.5 (sensibilidad 1).
        self.assertEqual(len(captured), 2)
        labels = [lab for lab, _ in captured]
        self.assertIn("fraud_probability", labels)
        self.assertIn("confidence_score", labels)
        for _, eps in captured:
            self.assertAlmostEqual(eps, 2.0)  # cruce corregido: ambas reciben ε_out

    @patch("app.model_client.predict")
    def test_legacy_reports_effective_epsilon_out(self, mock_predict):
        """legacy reporta el ε fijo del governor (1.0), no 0.0."""
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict(mode="legacy")
        self.assertEqual(data["privacy_accounting"]["epsilon_out"], 1.0)
        self.assertEqual(data["output_shield"]["epsilon_out"], 1.0)

    @patch("app.model_client.predict")
    def test_legacy_reports_epsilon_out_override(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        payload = {**self._PAYLOAD, "epsilon_out": 2.5}
        resp = self.client.post("/predict?mode=legacy", json=payload)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["privacy_accounting"]["epsilon_out"], 2.5)

    @patch("app.model_client.predict")
    def test_raw_reports_zero_epsilon_out(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict(mode="raw")
        self.assertEqual(data["privacy_accounting"]["epsilon_out"], 0.0)

    @patch("app.model_client.predict")
    def test_request_context_fields(self, mock_predict):
        mock_predict.return_value = dict(self._MODEL_RESPONSE)
        data = self._post_predict(mode="governed")
        ctx = data["request_context"]
        self.assertEqual(ctx["endpoint_mode"], "governed")
        self.assertIn("feature_count", ctx)
        self.assertIn("compare_modes", ctx)

    # --- ε_in por rol (input shield) -----------------------------------------

    def _post_capturing_epsilon_in(self, mode="governed", model_response=None, **extra):
        """POST /predict; devuelve (json, [ε_in que recibió realmente el input shield])."""
        import app as app_module
        captured = []
        real = app_module.input_dp_layer.apply_with_detail

        def spy(features, epsilon_in, delta=1e-6, pesos=None):
            captured.append(epsilon_in)
            return real(features, epsilon_in, delta, pesos=pesos)

        payload = {**self._PAYLOAD, **extra}
        respuesta = dict(model_response or self._MODEL_RESPONSE)
        with patch.object(app_module.input_dp_layer, "apply_with_detail", spy), \
             patch("app.model_client.predict", return_value=respuesta):
            resp = self.client.post(f"/predict?mode={mode}", json=payload)
        self.assertEqual(resp.status_code, 200)
        return resp.json(), captured

    def test_governed_rol_fija_epsilon_in_y_epsilon_out(self):
        """El rol fija ε_in (el que recibe el input shield) y ε_out; garantía = min(ε_in, N_SALIDAS·ε_out)."""
        for rol in ("analista", "supervisor"):
            with self.subTest(rol=rol):
                eps_in = config.ROL_EPSILON_IN[rol]
                eps_out = config.ROL_EPSILON_OUT[rol]
                data, aplicado = self._post_capturing_epsilon_in(rol=rol)
                pa = data["privacy_accounting"]
                self.assertEqual(aplicado, [eps_in])
                self.assertEqual(pa["epsilon_in_total"], eps_in)
                self.assertEqual(data["input_shield"]["epsilon_in_total"], eps_in)
                self.assertEqual(pa["epsilon_out"], eps_out)
                self.assertEqual(pa["n_sal"], config.N_SALIDAS)
                self.assertEqual(pa["epsilon_teorico_consulta"],
                                 min(eps_in, config.N_SALIDAS * eps_out))

    def test_governed_epsilon_independent_of_transaction(self):
        """Mismo rol con transacciones y predicciones distintas → mismo ε_in y mismo ε_out."""
        distinta = dict(Time=99999.0, V4=-4.2, V14=3.3, Amount=25000.0)
        modelo_a = {**self._MODEL_RESPONSE, "fraud_probability": 0.01, "is_fraud": 0, "confidence_score": 0.99}
        modelo_b = {**self._MODEL_RESPONSE, "fraud_probability": 0.99, "is_fraud": 1, "confidence_score": 0.51}
        for rol in ("analista", "supervisor"):
            with self.subTest(rol=rol):
                da, aplicado_a = self._post_capturing_epsilon_in(rol=rol, model_response=modelo_a)
                db, aplicado_b = self._post_capturing_epsilon_in(rol=rol, model_response=modelo_b, **distinta)
                self.assertEqual(aplicado_a, aplicado_b)
                for clave in ("epsilon_in_total", "epsilon_out", "epsilon_teorico_consulta"):
                    self.assertEqual(da["privacy_accounting"][clave], db["privacy_accounting"][clave])

    def test_governed_ignores_epsilon_in_override(self):
        """En governed transaction.epsilon_in no cambia el ε_in aplicado: decide el rol."""
        data, aplicado = self._post_capturing_epsilon_in(rol="analista", epsilon_in=9.9)
        self.assertEqual(aplicado, [config.ROL_EPSILON_IN["analista"]])
        self.assertEqual(data["privacy_accounting"]["epsilon_in_total"], config.ROL_EPSILON_IN["analista"])

    def test_raw_and_legacy_keep_baseline_epsilon_in(self):
        """raw/legacy sin cambios: ε_in = línea base 1.0, el rol no interviene y el override se respeta."""
        for mode in ("raw", "legacy"):
            with self.subTest(mode=mode, caso="linea_base"):
                data, aplicado = self._post_capturing_epsilon_in(mode=mode)
                self.assertEqual(aplicado, [1.0])
                self.assertEqual(data["privacy_accounting"]["epsilon_in_total"], 1.0)
            with self.subTest(mode=mode, caso="rol_no_interviene"):
                _, aplicado = self._post_capturing_epsilon_in(mode=mode, rol="supervisor")
                self.assertEqual(aplicado, [1.0])
            with self.subTest(mode=mode, caso="override"):
                data, aplicado = self._post_capturing_epsilon_in(mode=mode, epsilon_in=3.0)
                self.assertEqual(aplicado, [3.0])
                self.assertEqual(data["privacy_accounting"]["epsilon_in_total"], 3.0)

    def test_epsilon_teorico_consulta_in_raw_and_legacy(self):
        """raw: solo ε_in. legacy: min(ε_in, N_SALIDAS·ε_out) con ε_out = 1.0 del governor."""
        pa_raw = self._post_capturing_epsilon_in(mode="raw", epsilon_in=3.0)[0]["privacy_accounting"]
        self.assertEqual(pa_raw["epsilon_teorico_consulta"], 3.0)
        self.assertEqual(pa_raw["n_sal"], 0)
        pa_legacy = self._post_capturing_epsilon_in(mode="legacy", epsilon_in=3.0)[0]["privacy_accounting"]
        self.assertEqual(pa_legacy["epsilon_teorico_consulta"], 2.0)
        self.assertEqual(pa_legacy["n_sal"], config.N_SALIDAS)

    def test_invalid_rol_returns_422_in_every_mode_before_calling_model(self):
        for mode in ("raw", "legacy", "governed"):
            with self.subTest(mode=mode), patch("app.model_client.predict") as mock_predict:
                resp = self.client.post(f"/predict?mode={mode}", json={**self._PAYLOAD, "rol": "no_existe"})
                self.assertEqual(resp.status_code, 422)
                self.assertIn("rol inválido", resp.json()["detail"])
                mock_predict.assert_not_called()


# ===========================================================================
# Tests del parámetro de capas en /predict (Parte A)
# ===========================================================================

@unittest.skipUnless(_HAS_FASTAPI, "fastapi not installed")
class TestCapasPredict(unittest.TestCase):
    """Nivel 1: cada configuración de `capas` añade ruido solo donde corresponde."""

    _MODEL_RESPONSE = {
        "is_fraud": 1, "fraud_probability": 0.85, "confidence_score": 0.90,
        "message": "FRAUDE DETECTADO",
    }
    _PAYLOAD = {
        "Time": 0.0, "V1": -1.35, "V2": -0.07, "V3": 2.53, "V4": 1.38, "V5": -0.33,
        "V6": 0.46, "V7": 0.24, "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55,
        "V12": -0.62, "V13": -0.99, "V14": -0.31, "Amount": 149.62,
    }

    def setUp(self):
        from fastapi.testclient import TestClient
        from app import app
        self.client = TestClient(app)

    def _run(self, capas, mode="governed"):
        """POST /predict?capas=…; devuelve (resp, lista_eps_in_del_input, labels_output)."""
        import app as app_module
        input_calls = []
        real_in = app_module.input_dp_layer.apply_with_detail

        def spy_in(features, epsilon_in, delta=1e-6, pesos=None):
            input_calls.append(epsilon_in)
            return real_in(features, epsilon_in, delta, pesos=pesos)

        out_labels = []
        real_out = DifferentialPrivacyLayer._apply_dp

        def spy_out(self, value, lower_bound, upper_bound, epsilon, delta=1e-6,
                    label="value", mechanism=None):
            if label in ("fraud_probability", "confidence_score"):
                out_labels.append(label)
            return real_out(self, value, lower_bound, upper_bound, epsilon,
                            delta=delta, label=label, mechanism=mechanism)

        with patch.object(app_module.input_dp_layer, "apply_with_detail", spy_in), \
             patch.object(DifferentialPrivacyLayer, "_apply_dp", spy_out), \
             patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
            resp = self.client.post(f"/predict?mode={mode}&capas={capas}", json=dict(self._PAYLOAD))
        return resp, input_calls, out_labels

    def test_default_es_ambas(self):
        """Sin `capas` en la query, la configuración es 'ambas'."""
        with patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
            resp = self.client.post("/predict?mode=governed", json=dict(self._PAYLOAD))
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["request_context"]["capas"], "ambas")
        self.assertTrue(data["input_shield"]["activa"])
        self.assertTrue(data["output_shield"]["activa"])

    def test_ruido_solo_donde_corresponde(self):
        casos = {
            "ambas": (True, True),
            "solo_entrada": (True, False),
            "solo_salida": (False, True),
            "ninguna": (False, False),
        }
        for capas, (entrada, salida) in casos.items():
            with self.subTest(capas=capas):
                resp, input_calls, out_labels = self._run(capas)
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                # El input shield se invoca si y solo si la entrada está activa.
                self.assertEqual(bool(input_calls), entrada)
                # El output shield perturba p y conf si y solo si la salida está activa.
                self.assertEqual(bool(out_labels), salida)
                self.assertEqual(data["input_shield"]["activa"], entrada)
                self.assertEqual(data["output_shield"]["activa"], salida)
                self.assertEqual(data["layer_experiment"]["entrada_activa"], entrada)
                self.assertEqual(data["layer_experiment"]["salida_activa"], salida)

    def test_ninguna_devuelve_valor_exacto(self):
        """'ninguna' no añade ruido: la muestra iguala exactamente la del modelo."""
        resp, input_calls, out_labels = self._run("ninguna")
        self.assertEqual(resp.status_code, 200)
        sample = resp.json()["output_shield"]["sample"]
        self.assertEqual(input_calls, [])
        self.assertEqual(out_labels, [])
        self.assertAlmostEqual(sample["fraud_probability"], self._MODEL_RESPONSE["fraud_probability"])
        self.assertAlmostEqual(sample["confidence_score"], self._MODEL_RESPONSE["confidence_score"])

    def test_laboratorio_rechaza_configuraciones_que_exponen_features(self):
        """Fuera de laboratorio, solo_salida y ninguna → 403; ambas y solo_entrada → 200."""
        with patch.object(config, "EVALUATION_MODE", False):
            with patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
                for capas in ("solo_salida", "ninguna"):
                    with self.subTest(capas=capas, lab=False):
                        r = self.client.post(f"/predict?mode=governed&capas={capas}", json=dict(self._PAYLOAD))
                        self.assertEqual(r.status_code, 403)
                for capas in ("ambas", "solo_entrada"):
                    with self.subTest(capas=capas, lab=False):
                        r = self.client.post(f"/predict?mode=governed&capas={capas}", json=dict(self._PAYLOAD))
                        self.assertEqual(r.status_code, 200)

    def test_capas_invalida_400(self):
        with patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
            r = self.client.post("/predict?mode=governed&capas=mitad", json=dict(self._PAYLOAD))
        self.assertEqual(r.status_code, 400)

    def test_raw_y_governed_sin_cambios_con_default(self):
        """Con capas por defecto, raw no lleva ruido de salida y governed sí (sin cambios)."""
        _, _, out_raw = self._run("ambas", mode="raw")
        self.assertEqual(out_raw, [])  # raw nunca perturba la salida
        _, _, out_gov = self._run("ambas", mode="governed")
        self.assertEqual(len(out_gov), 2)  # governed perturba p y conf

    def test_accounting_uniforme_escalar_y_desglose(self):
        """Modo uniforme: epsilon_per_feature escalar (= ε_in/n) y epsilon_por_feature dict."""
        with patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
            resp = self.client.post("/predict?mode=governed&capas=solo_entrada",
                                    json=dict(self._PAYLOAD))
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        sh = data["input_shield"]
        n = data["request_context"]["feature_count"]
        self.assertEqual(sh["reparto"], "uniforme")
        self.assertAlmostEqual(sh["epsilon_per_feature"], sh["epsilon_in_total"] / n)
        self.assertIsInstance(sh["epsilon_por_feature"], dict)
        self.assertEqual(len(sh["epsilon_por_feature"]), n)
        for v in sh["epsilon_por_feature"].values():
            self.assertAlmostEqual(v, sh["epsilon_per_feature"])

    def test_accounting_beta_j_escalar_null_y_desglose(self):
        """Modo beta_j: epsilon_per_feature = null; epsilon_por_feature dict (V4 el mayor ε)."""
        import app as app_module
        from reparto_epsilon import cargar_pesos_beta_j
        pesos = cargar_pesos_beta_j()
        with patch.object(app_module, "REPARTO_EPSILON_IN", "beta_j"), \
             patch.object(app_module, "PESOS_BETA_J", pesos), \
             patch("app.model_client.predict", return_value=dict(self._MODEL_RESPONSE)):
            resp = self.client.post("/predict?mode=governed&capas=solo_entrada",
                                    json=dict(self._PAYLOAD))
        self.assertEqual(resp.status_code, 200)
        sh = resp.json()["input_shield"]
        self.assertEqual(sh["reparto"], "beta_j")
        self.assertIsNone(sh["epsilon_per_feature"])
        desg = sh["epsilon_por_feature"]
        self.assertIsInstance(desg, dict)
        self.assertEqual(max(desg, key=desg.get), "V4")
        self.assertAlmostEqual(sum(desg.values()), sh["epsilon_in_total"])


def run_tests():
    """Ejecutar todos los tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Agregar tests
    suite.addTests(loader.loadTestsFromTestCase(TestOutputEpsilonSelector))
    suite.addTests(loader.loadTestsFromTestCase(TestInputEpsilonSelector))
    suite.addTests(loader.loadTestsFromTestCase(TestRoleEpsilonConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestPrivacyLayer))
    suite.addTests(loader.loadTestsFromTestCase(TestModelAPIClient))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestNoiseMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestClassificationMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestPrivacyMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestGovernorMonotonicity))
    suite.addTests(loader.loadTestsFromTestCase(TestPredictSchema))
    suite.addTests(loader.loadTestsFromTestCase(TestCapasPredict))

    # Ejecutar
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  🧪 TESTS: Privacy API")
    print("="*70 + "\n")

    result = run_tests()

    # Resumen
    print("\n" + "="*70)
    if result.wasSuccessful():
        print(f"  ✓ Todos los tests pasaron ({result.testsRun} tests)")
    else:
        print(f"  ✗ {len(result.failures)} fallos, {len(result.errors)} errores")
    print("="*70 + "\n")


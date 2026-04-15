clc; clear; close all;

% =========================================================
% Parameters
% =========================================================
N = 64;                 % subcarriers
CP = 16;                % cyclic prefix
numUsers = 2;
numRx = 2;              % receive antennas
SNR_dB = 0:5:25;
numIter = 100;

SER = zeros(numUsers, length(SNR_dB));

% Power allocation (NOMA)
power_alloc = [0.8 0.2];

% =========================================================
% Simulation
% =========================================================
for snr_idx = 1:length(SNR_dB)

    snr = SNR_dB(snr_idx);
    noise_var = 10^(-snr/10);

    err = zeros(numUsers,1);
    total = 0;

    for iter = 1:numIter

        % -------------------------
        % Transmit signals
        % -------------------------
        bits = randi([0 1], numUsers, 2*N);
        symbols = (2*bits(:,1:2:end)-1) + 1j*(2*bits(:,2:2:end)-1);
        symbols = symbols / sqrt(2);

        % OFDM modulation
        x_time = zeros(numUsers, N+CP);

        for u = 1:numUsers
            x = ifft(symbols(u,:), N);
            x_cp = [x(end-CP+1:end) x];
            x_time(u,:) = sqrt(power_alloc(u)) * x_cp;
        end

        % -------------------------
        % Channel (MIMO Rayleigh)
        % -------------------------
        H = (randn(numRx,numUsers,N) + 1j*randn(numRx,numUsers,N))/sqrt(2);

        y_time = zeros(numRx, N+CP);

        for r = 1:numRx
            for u = 1:numUsers
                h = squeeze(H(r,u,:)).';
                y_time(r,:) = y_time(r,:) + conv(x_time(u,:), h, 'same');
            end
        end

        % Add noise
        noise = sqrt(noise_var/2)*(randn(size(y_time)) + 1j*randn(size(y_time)));
        y_time = y_time + noise;

        % -------------------------
        % OFDM demodulation
        % -------------------------
        Y = zeros(numRx, N);

        for r = 1:numRx
            y = y_time(r, CP+1:end);
            Y(r,:) = fft(y, N);
        end

        % -------------------------
        % SIC Receiver
        % -------------------------
        Y_res = Y;

        for k = 1:numUsers

            % pseudo-inverse equalization
            Hk = squeeze(H(:,k,:));
            est = zeros(1,N);

            for n = 1:N
                hk = Hk(:,n);
                est(n) = pinv(hk) * Y_res(:,n);
            end

            % remove power
            est = est / sqrt(power_alloc(k));

            % hard decision
            est_sym = sign(real(est)) + 1j*sign(imag(est));
            est_sym = est_sym / sqrt(2);

            % error count
            err(k) = err(k) + sum(est_sym ~= symbols(k,:));

            % cancel signal
            for r = 1:numRx
                for n = 1:N
                    Y_res(r,n) = Y_res(r,n) - sqrt(power_alloc(k)) * H(r,k,n) * est_sym(n);
                end
            end
        end

        total = total + N;
    end

    SER(:,snr_idx) = err / total;
end

% =========================================================
% Plot
% =========================================================
figure;
semilogy(SNR_dB, SER(1,:), '-o'); hold on;
semilogy(SNR_dB, SER(2,:), '-s');
grid on;
xlabel('SNR (dB)');
ylabel('SER');
legend('User 1','User 2');
title('Uplink NOMA MIMO-OFDM SER');